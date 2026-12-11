"""Generisanje traga: mreža dobija stanje i zadatak i piše trag token po token.

Režim "greedy" uvek bira najverovatniji sledeći token (koristi se za proveru).
Režim "sample" bira token nasumično prema verovatnoćama mreže, pa isti upit može da
da različite greške, kao različiti učenici iz istog stanja (koristi se za blizance).
"""
from collections import defaultdict

import torch

from .serialize import parse_output, prompt_text


def pick_device(name=None):
    """Uređaj: zadat argumentom, inače mps (Mac M-čip), pa cuda, pa cpu."""
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, mode="greedy", temperature=1.0, batch_size=512,
                   seed=0, max_new=None):
    """Za listu upita (tekst do i uključujući <A>) vraća listu izlaza (tekst posle <A>).

    Upiti se grupišu po dužini, pa u batch-u nema paddinga u upitu. Generisanje staje
    kad svi nizovi u batch-u napišu <EOS> ili kad se popuni kontekst modela.
    """
    model.eval()
    device = next(model.parameters()).device
    context = model.config.context
    sampler = torch.Generator().manual_seed(seed)          # nasumičnost samo preko seed-a
    encoded = [tokenizer.encode(p) for p in prompts]
    groups = defaultdict(list)
    for i, ids in enumerate(encoded):
        groups[len(ids)].append(i)
    outputs = [None] * len(prompts)
    for length in sorted(groups):
        indices = groups[length]
        for start in range(0, len(indices), batch_size):
            chunk = indices[start:start + batch_size]
            # Batch se dopunjava ponovljenim prvim upitom do stepena dvojke (16, 32, ...),
            # da bi bilo malo različitih oblika tenzora (na mps-u se kerneli tada ne
            # kompajliraju ponovo za svaku veličinu). Dopunski redovi se posle odbacuju.
            rows = [encoded[i] for i in chunk]
            target = 16
            while target < len(rows):
                target *= 2
            rows += [rows[0]] * (min(target, batch_size) - len(rows))
            ids = torch.tensor(rows, dtype=torch.long, device=device)
            done = torch.zeros(len(rows), dtype=torch.bool, device=device)
            limit = context - length if max_new is None else min(max_new, context - length)
            for _ in range(limit):
                logits = model(ids)[:, -1, :]
                if mode == "greedy":
                    next_id = logits.argmax(dim=-1)
                else:
                    probs = torch.softmax(logits.float() / temperature, dim=-1).cpu()
                    next_id = torch.multinomial(probs, 1, generator=sampler).squeeze(1).to(device)
                # Niz koji je već završio dobija padding umesto novih tokena.
                next_id = torch.where(done, torch.full_like(next_id, tokenizer.pad_id), next_id)
                ids = torch.cat([ids, next_id[:, None]], dim=1)
                done |= next_id == tokenizer.eos_id
                if bool(done.all()):
                    break
            for row, i in enumerate(chunk):
                new = [t for t in ids[row, length:].tolist() if t != tokenizer.pad_id]
                if tokenizer.eos_id in new:
                    new = new[:new.index(tokenizer.eos_id) + 1]
                outputs[i] = tokenizer.decode(new)
    return outputs


def generate(model, tokenizer, state_bits, task, mode="sample", temperature=1.0, seed=0):
    """Trag za jedno stanje (8 bitova) i jedan zadatak. Vraća (tekst traga, odgovor)."""
    output = generate_batch(model, tokenizer, [prompt_text(state_bits, task)], mode=mode,
                            temperature=temperature, seed=seed)[0]
    return output, parse_output(output)[1]
