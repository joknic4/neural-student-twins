"""Treniranje blizanca: predviđanje sledećeg tokena (teacher forcing), loss samo posle <A>.

Tok: podaci -> tokenizer -> model -> AdamW sa warmup + cosine rasporedom -> na kraju
svake epohe validacija (loss i greedy metrike na 1000 fiksnih primera) -> čuva se
najbolji model po metrici "ocena se poklapa", uz early stopping.
"""
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import collate, encode_frame, length_batches, load_examples, split_train_val
from .evaluate import METRICS, evaluate_pairs, summarize
from .generate import pick_device
from .model import TwinConfig, TwinTransformer, masked_loss
from .tokenizer import CharTokenizer

DEFAULTS = {
    "batch_size": 256,
    "epochs": 30,
    "lr": 5e-4,
    "betas": (0.9, 0.95),
    "weight_decay": 0.1,
    "grad_clip": 1.0,
    "warmup_steps": 500,
    "min_lr_ratio": 0.1,
    "patience": 5,
    "val_fraction": 0.05,
    "val_examples": 1000,
    "context_margin": 16,
    "pad_multiple": 8,
    "select_metric": "grade_match",   # validaciona metrika po kojoj se bira najbolji model
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, lr, betas, weight_decay):
    """AdamW; weight decay samo na težinama linearnih slojeva (ne na LayerNorm, embedding i bias)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.dim() >= 2 and "embedding" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)


def lr_factor(step, warmup, total, min_ratio):
    """Linearni warmup, pa cosine pad do min_ratio početnog lr."""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_loss(model, encoded, tokenizer, batch_size, device):
    model.eval()
    total, weight = 0.0, 0.0
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    for start in range(0, len(order), batch_size):
        batch = [encoded[i] for i in order[start:start + batch_size]]
        x, y, mask = collate(batch, tokenizer.pad_id, tokenizer.answer_id, DEFAULTS["pad_multiple"])
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        loss = masked_loss(model(x), y, mask)
        total += float(loss) * float(mask.sum())
        weight += float(mask.sum())
    return total / weight


def train(data_dir, out_dir, epochs=None, device=None, max_steps=None, seed=0, log=print, **overrides):
    """Trenira model i upisuje model.pt, config.json, vocab.json, train_log.csv i metrics.json."""
    settings = {**DEFAULTS, **overrides}
    epochs = epochs or settings["epochs"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    device = pick_device(device)

    # Podaci, tokenizer i podela na trening i validaciju.
    examples = load_examples(data_dir)
    frame = examples.frame
    tokenizer = CharTokenizer.build(frame["text"])
    tokenizer.save(out / "vocab.json")
    max_len = int(frame["text"].map(lambda t: len(tokenizer.encode(t))).max())
    train_frame, val_frame = split_train_val(frame, settings["val_fraction"], seed)
    train_ids = encode_frame(train_frame, tokenizer)
    train_lengths = [len(ids) for ids in train_ids]
    val_ids = encode_frame(val_frame, tokenizer)
    val_sample = val_frame.sample(n=min(settings["val_examples"], len(val_frame)),
                                  random_state=seed)
    log(f"rečnik: {len(tokenizer)} tokena | najduži niz: {max_len} | "
        f"trening: {len(train_frame)} | validacija: {len(val_frame)} "
        f"({val_frame['task_id'].nunique()} zadataka) | dopisan odgovor: {examples.appended} redova")

    # Model i optimizator.
    config = TwinConfig(vocab_size=len(tokenizer), context=max_len + settings["context_margin"])
    config.save(out / "config.json")
    model = TwinTransformer(config).to(device)
    log(f"parametara: {model.num_parameters():,} | uređaj: {device}")
    optimizer = make_optimizer(model, settings["lr"], settings["betas"], settings["weight_decay"])
    steps_per_epoch = math.ceil(len(train_ids) / settings["batch_size"])
    total_steps = max_steps or epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: lr_factor(s, settings["warmup_steps"], total_steps, settings["min_lr_ratio"]))

    rng = np.random.default_rng(seed)
    history, best, bad_epochs, step = [], -1.0, 0, 0
    start_time = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, count = 0.0, 0
        epoch_start = time.time()
        for indices in length_batches(train_lengths, settings["batch_size"], rng):
            batch = [train_ids[i] for i in indices]
            x, y, mask = collate(batch, tokenizer.pad_id, tokenizer.answer_id, settings["pad_multiple"])
            x, y, mask = x.to(device), y.to(device), mask.to(device)
            loss = masked_loss(model(x), y, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
            optimizer.step()
            scheduler.step()
            running += loss.item()
            count += 1
            step += 1
            if max_steps and step >= max_steps:
                break

        # Validacija na kraju epohe.
        val_loss = evaluate_loss(model, val_ids, tokenizer, settings["batch_size"], device)
        metrics = summarize(evaluate_pairs(model, tokenizer, val_sample, examples.tasks))["overall"]
        row = {"epoch": epoch, "step": step, "train_loss": running / max(count, 1),
               "val_loss": val_loss, **{f"val_{m}": metrics[m] for m in METRICS},
               "lr": scheduler.get_last_lr()[0], "seconds": time.time() - epoch_start}
        history.append(row)
        pd.DataFrame(history).to_csv(out / "train_log.csv", index=False)
        log(f"epoha {epoch}: train {row['train_loss']:.4f} | val {val_loss:.4f} | "
            f"ocena se poklapa {metrics['grade_match']:.3f} | odgovor moguć "
            f"{metrics['answer_possible']:.3f} | trag moguć {metrics['trace_possible']:.3f} | "
            f"{row['seconds']:.0f} s")

        if metrics[settings["select_metric"]] > best:
            best, bad_epochs = metrics[settings["select_metric"]], 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            bad_epochs += 1
        if bad_epochs >= settings["patience"] or (max_steps and step >= max_steps):
            break

    train_seconds = time.time() - start_time
    log(f"treniranje: {train_seconds / 60:.1f} min, {step} koraka")

    # Završna provera najboljeg modela na test, dijagnostičkim i FrcSub zadacima.
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    results = {}
    for split in ("test", "diagnostic", "frcsub"):
        result = evaluate_pairs(model, tokenizer, frame[frame["split"] == split], examples.tasks)
        result.to_parquet(out / f"eval_{split}.parquet", index=False)
        results[split] = summarize(result)
        log(f"{split}: " + ", ".join(f"{m} {results[split]['overall'][m]:.3f}" for m in METRICS))
    (out / "metrics.json").write_text(json.dumps({
        "device": str(device),
        "seed": seed,
        "parameters": model.num_parameters(),
        "vocab_size": len(tokenizer),
        "max_length": max_len,
        "context": config.context,
        "train_rows": len(train_frame),
        "val_rows": len(val_frame),
        "appended_answer_rows": examples.appended,
        "epochs_run": len(history),
        "steps": step,
        "train_minutes": round(train_seconds / 60, 2),
        "select_metric": settings["select_metric"],
        "best_val_metric": best,
        "best_epoch": int(max(history, key=lambda r: r[f"val_{settings['select_metric']}"])["epoch"]),
        "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in settings.items()},
        "results": results,
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def load_model(out_dir, device=None):
    """Učitava sačuvan model i tokenizer."""
    out = Path(out_dir)
    device = pick_device(device)
    config = TwinConfig.load(out / "config.json")
    model = TwinTransformer(config)
    model.load_state_dict(torch.load(out / "model.pt", map_location="cpu"))
    return model.to(device).eval(), CharTokenizer.load(out / "vocab.json")
