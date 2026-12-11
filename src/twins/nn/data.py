"""Priprema podataka za mrežu: nizovi iz dataseta, podela train/val, maska loss-a i batch-evi."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from ..generate import load_dataset, tasks_from_frame
from ..skills import SKILLS
from .serialize import completion_text, prompt_text, trace_segments


@dataclass
class Examples:
    """Svi redovi dataseta kao nizovi, uz zadatke kao Task objekte."""
    frame: pd.DataFrame          # jedan red = jedan odgovor (učenik × zadatak)
    tasks: dict                  # task_id -> Task
    appended: int                # broj redova kojima je odgovor dopisan na kraj traga


def load_examples(data_dir):
    """Učitava dataset i pravi niz za svaki odgovor.

    Kolone: student_id, state_id, bits, task_id, family, kind, split, prompt,
    completion, text, answer, correct (ocena generatora).
    """
    tasks_df, students_df, responses_df = load_dataset(data_dir)
    tasks = {t.task_id: t for t in tasks_from_frame(tasks_df)}
    students = students_df.set_index("student_id")
    bits = {sid: [int(row[v]) for v in SKILLS] for sid, row in students.iterrows()}
    family = tasks_df.set_index("task_id")["family"]

    prompts, completions, appended = [], [], 0
    prompt_cache = {}
    for sid, tid, trace, answer in zip(responses_df["student_id"], responses_df["task_id"],
                                       responses_df["trace"], responses_df["answer"]):
        key = (students.at[sid, "state_id"], tid)
        if key not in prompt_cache:
            prompt_cache[key] = prompt_text(bits[sid], tasks[tid])
        segments, added = trace_segments(list(trace), answer)
        appended += added
        prompts.append(prompt_cache[key])
        completions.append(completion_text(segments))

    frame = pd.DataFrame({
        "student_id": responses_df["student_id"].values,
        "state_id": responses_df["student_id"].map(students["state_id"]).values,
        "task_id": responses_df["task_id"].values,
        "family": responses_df["task_id"].map(family).values,
        "split": responses_df["split"].values,
        "prompt": prompts,
        "completion": completions,
        "answer": responses_df["answer"].values,
        "correct": responses_df["correct"].values,
    })
    frame["kind"] = frame["task_id"].map(lambda t: tasks[t].kind)
    frame["text"] = frame["prompt"] + frame["completion"]
    frame["bits"] = frame["student_id"].map(bits)
    return Examples(frame=frame, tasks=tasks, appended=appended)


def split_train_val(frame, val_fraction=0.05, seed=0):
    """Od trening zadataka izdvaja val_fraction po task_id (stratifikovano po familiji).

    Isti zadatak nikad nije i u treningu i u validaciji. Vraća (train, val).
    """
    train = frame[frame["split"] == "train"]
    rng = np.random.default_rng(seed)
    val_tasks = set()
    for _, ids in train.groupby("family")["task_id"]:
        unique = np.array(sorted(ids.unique()))
        k = max(1, int(round(val_fraction * len(unique))))
        val_tasks.update(rng.choice(unique, size=k, replace=False).tolist())
    is_val = train["task_id"].isin(val_tasks)
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


def encode_frame(frame, tokenizer):
    """Svaki niz u listu ID-jeva tokena."""
    return [tokenizer.encode(text) for text in frame["text"]]


def loss_mask(ids, answer_id):
    """Maska loss-a za jedan niz: 1 samo za tokene posle <A> (uključujući <EOS>)."""
    position = ids.index(answer_id)
    return [0] * (position + 1) + [1] * (len(ids) - position - 1)


def collate(batch, pad_id, answer_id, multiple=1):
    """Batch nizova -> (ulaz, cilj, maska), sa paddingom do najdužeg niza u batch-u.

    Ulaz su svi tokeni osim poslednjeg, cilj su svi osim prvog (predviđa se sledeći
    token). Maska je 1 samo gde je cilj token posle <A>; padding ima masku 0.
    Dužina se zaokružuje na umnožak `multiple` (na mps-u to smanjuje broj različitih
    oblika tenzora, pa i ponovno kompajliranje).
    """
    length = max(len(ids) for ids in batch) - 1
    length = -(-length // multiple) * multiple
    x = torch.full((len(batch), length), pad_id, dtype=torch.long)
    y = torch.full((len(batch), length), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.float)
    for i, ids in enumerate(batch):
        n = len(ids) - 1
        x[i, :n] = torch.tensor(ids[:-1])
        y[i, :n] = torch.tensor(ids[1:])
        mask[i, :n] = torch.tensor(loss_mask(ids, answer_id)[1:], dtype=torch.float)
    return x, y, mask


def length_batches(lengths, batch_size, rng, block=50):
    """Redosled batch-eva za jednu epohu: nasumično, ali nizovi slične dužine idu zajedno.

    Indeksi se izmešaju, podele u blokove od `block` batch-eva, svaki blok se sortira po
    dužini i iseče na batch-eve, pa se batch-evi ponovo izmešaju. Tako je padding mali,
    a redosled i dalje nasumičan.
    """
    order = rng.permutation(len(lengths))
    batches = []
    for start in range(0, len(order), batch_size * block):
        chunk = sorted(order[start:start + batch_size * block], key=lambda i: lengths[i])
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    rng.shuffle(batches)
    return batches
