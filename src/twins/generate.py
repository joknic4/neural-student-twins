"""Pravi dataset iz configa: zadaci, učenici i odgovori.

Sva slučajnost ide kroz seed iz configa (i poseban seed za dijagnostički test),
pa isti config daje isti dataset.
"""
import json
import platform
import subprocess
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .bugs import catalog_records
from .families import (FAMILIES, Task, generate_diagnostic, generate_family, generate_frcsub,
                       q_vector)
from .fraction import Number, parse, to_text
from .skills import (DIFFICULTY_ORDER, MAX_RANK_GAP, PREREQUISITES, SKILL_IDS, SKILL_NAMES,
                     SKILLS, STATE_IDS, STATE_SKILLS, TRANSITIONS, hasse_edges)
from .student import assign_tasks, make_students, respond

ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- zadaci

def build_tasks(config, root=ROOT):
    """Svi zadaci: F1–F12 (train/test), D1–D8 (diagnostic) i FrcSub 20 (frcsub)."""
    numbers = config["numbers"]
    diagnostic = generate_diagnostic(np.random.default_rng(config["diagnostic_seed"]),
                                     numbers, config["diagnostic_per_skill"])
    frcsub = generate_frcsub(root / config["paths"]["frcsub_items"])
    seeds = np.random.SeedSequence(config["seed"]).spawn(4)
    task_rng, split_rng = np.random.default_rng(seeds[0]), np.random.default_rng(seeds[1])
    exclude = {t.text for t in diagnostic + frcsub}
    family_tasks = []
    for family in FAMILIES:
        tasks = generate_family(family, task_rng, numbers, config["tasks_per_family"], exclude)
        exclude |= {t.text for t in tasks}
        n_test = max(1, int(round(config["test_fraction"] * len(tasks))))
        test_idx = set(split_rng.permutation(len(tasks))[:n_test].tolist())
        for i, task in enumerate(tasks):
            task.split = "test" if i in test_idx else "train"
        family_tasks.extend(tasks)
    return family_tasks + diagnostic + frcsub


def tasks_frame(tasks):
    rows = []
    for t in tasks:
        b = t.b if t.b is not None else Number(None, None, None)
        rows.append({
            "task_id": t.task_id, "family": t.family, "kind": t.kind, "split": t.split,
            "w1": t.a.w, "n1": t.a.n, "d1": t.a.d, "w2": b.w, "n2": b.n, "d2": b.d,
            "text": t.text, "correct": to_text(t.correct),
            "correct_intermediate": to_text(t.correct_intermediate) if t.correct_intermediate else None,
            **q_vector(t),
            "diag_skill": t.diag_skill, "frcsub_item": t.frcsub_item,
        })
    frame = pd.DataFrame(rows)
    for col in ("w2", "n2", "d2"):
        frame[col] = frame[col].astype("Int64")
    for col in ("w1", "n1", "d1"):
        frame[col] = frame[col].astype("int64")
    return frame


def _present(x):
    return x is not None and not pd.isna(x)


def tasks_from_frame(frame):
    """Obrnuto od tasks_frame: Task objekti iz tabele (za provere nad datasetom)."""
    tasks = []
    for row in frame.itertuples(index=False):
        b = None if pd.isna(row.d2) else Number(int(row.w2), int(row.n2), int(row.d2))
        tasks.append(Task(
            task_id=row.task_id, family=row.family, kind=row.kind,
            a=Number(int(row.w1), int(row.n1), int(row.d1)), b=b, text=row.text,
            q=frozenset(v for v in SKILLS if getattr(row, f"q_{v}")),
            correct=parse(row.correct),
            correct_intermediate=parse(row.correct_intermediate) if _present(row.correct_intermediate) else None,
            diag_skill=row.diag_skill if _present(row.diag_skill) else None,
            frcsub_item=row.frcsub_item if _present(row.frcsub_item) else None, split=row.split,
        ))
    return tasks


# ---------------------------------------------------------------- učenici i odgovori

def students_frame(students):
    return pd.DataFrame([{
        "student_id": s.student_id, "state_id": s.state_id,
        **{v: int(v in s.skills) for v in SKILLS},
        "bug_choice": json.dumps(s.bug_choice, sort_keys=True),
        "strategy": s.strategy, "consistency": s.consistency, "slip": s.slip, "omit": s.omit,
    } for s in students])


def build_responses(tasks, students, config, rng):
    """Odgovori: 40 zadataka iz train dela, nekoliko iz test dela (za kasniju
    evaluaciju blizanaca), ceo dijagnostički test i FrcSub 20."""
    by_split = {"train": {}, "test": {}}
    for t in tasks:
        if t.split in by_split:
            by_split[t.split].setdefault(t.family, []).append(t)
    fixed = [t for t in tasks if t.split in ("diagnostic", "frcsub")]
    cache, rows = {}, []
    for student in students:
        assigned = assign_tasks(by_split["train"], config["tasks_per_student"], rng)
        assigned += assign_tasks(by_split["test"], config["test_tasks_per_student"], rng)
        for task in assigned + fixed:
            relevant = tuple(sorted(student.bug_choice.items()))
            key = (task.task_id, student.state_id, relevant)
            if key not in cache:
                cache[key] = _response_row(task, respond(task, student, rng))
            rows.append({"student_id": student.student_id, "task_id": task.task_id,
                         "split": task.split, **cache[key]})
    frame = pd.DataFrame(rows)
    frame["intermediate_ok"] = frame["intermediate_ok"].astype("boolean")
    return frame


def _response_row(task, solution):
    from .solver import grade_solution
    grade = grade_solution(task, solution)
    return {
        "answer": to_text(solution.answer),
        "answer_clean": to_text(solution.answer_clean),
        "intermediate": to_text(solution.intermediate) if solution.intermediate else None,
        "trace": solution.trace,
        "bugs": list(solution.bugs),
        "slipped": bool(solution.slipped),
        "omitted": False,
        "value_ok": bool(grade["value_ok"]),
        "form_ok": bool(grade["form_ok"]),
        "intermediate_ok": grade["intermediate_ok"],
        "correct": int(grade["correct"]),
    }


# ---------------------------------------------------------------- opisi (JSON)

def states_record():
    return {
        "skills": [{"id": v, "code_name": SKILL_IDS[v], "name": SKILL_NAMES[v]} for v in SKILLS],
        "difficulty_order": DIFFICULTY_ORDER,
        "max_rank_gap": MAX_RANK_GAP,
        "prerequisites": [list(p) for p in PREREQUISITES],
        "states": [{"id": s, "skills": sorted(STATE_SKILLS[s])} for s in STATE_IDS],
        "transitions": [{"from": u, "to": v, "skill": k} for u, v, k in TRANSITIONS],
        "target_implications": sorted([list(e) for e in hasse_edges()]),
    }


def families_record(tasks):
    counts = pd.Series([(t.family, t.split) for t in tasks]).value_counts()
    records = []
    for f in FAMILIES:
        records.append({
            "id": f.id, "description": f.description, "example": f.example,
            "condition": f.condition, "target": sorted(f.target), "optional": sorted(f.optional),
            "source": f.source,
            "train": int(counts.get((f.id, "train"), 0)), "test": int(counts.get((f.id, "test"), 0)),
        })
    for k, skill in enumerate(SKILLS, 1):
        records.append({
            "id": f"D{k}", "description": f"dijagnostički zadatak za {skill}",
            "example": next(t.text for t in tasks if t.family == f"D{k}"),
            "condition": f"Q-red sadrži {skill} i samo njene preduslove",
            "target": [skill], "optional": [], "source": "Ekspertski prostor znanja",
            "diagnostic": sum(t.family == f"D{k}" for t in tasks),
        })
    records.append({
        "id": "FrcSub", "description": "20 originalnih FrcSub zadataka",
        "example": "3 7/8 − 2", "condition": "tekstovi iz data/items_and_skills.md",
        "target": [], "optional": [], "source": "Tatsuoka 1990; de la Torre i Douglas 2004",
        "frcsub": sum(t.family == "FrcSub" for t in tasks),
    })
    return records


def _git_info(root):
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "configs"],
                                    cwd=root, capture_output=True, text=True).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return None, None


def sample_frame(responses, tasks_df, students_df, rng, size=200):
    picked = responses.iloc[np.sort(rng.choice(len(responses), size=size, replace=False))]
    sample = picked.merge(tasks_df[["task_id", "family", "text", "correct"]], on="task_id",
                          suffixes=("", "_task"))
    sample = sample.merge(students_df[["student_id", "state_id"]], on="student_id")
    sample["trace"] = sample["trace"].map(
        lambda steps: " | ".join(f"{s['step']}: {s['rule']} -> {s['result']}" for s in steps))
    sample["bugs"] = sample["bugs"].map(lambda b: ", ".join(b))
    return sample.rename(columns={"correct_task": "correct_answer"})[[
        "student_id", "state_id", "task_id", "family", "split", "text", "correct_answer",
        "answer", "intermediate", "value_ok", "form_ok", "correct", "bugs", "trace"]]


# ---------------------------------------------------------------- glavni ulaz

def build_dataset(config_path, root=ROOT, out_dir=None, overwrite=False):
    """Generiše ceo dataset i upisuje ga u datasets/<name>/. Vraća putanju foldera."""
    root = Path(root)
    config = load_config(config_path)
    out = Path(out_dir) if out_dir else root / config["paths"]["output"] / config["name"]
    if (out / "tasks.parquet").exists() and not overwrite:
        raise FileExistsError(f"{out} već postoji; nova verzija ide u novi folder")
    out.mkdir(parents=True, exist_ok=True)

    seeds = np.random.SeedSequence(config["seed"]).spawn(4)
    student_rng, assign_rng = np.random.default_rng(seeds[2]), np.random.default_rng(seeds[3])

    tasks = build_tasks(config, root)
    students = make_students(config, student_rng)
    responses = build_responses(tasks, students, config, assign_rng)
    tasks_df, students_df = tasks_frame(tasks), students_frame(students)

    tasks_df.to_parquet(out / "tasks.parquet", index=False)
    students_df.to_parquet(out / "students.parquet", index=False)
    responses.to_parquet(out / "responses.parquet", index=False)
    sample_frame(responses, tasks_df, students_df, np.random.default_rng(config["seed"])).to_csv(
        out / "sample.csv", index=False)

    def dump(name, data):
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")

    dump("states.json", states_record())
    dump("bugs.json", catalog_records())
    dump("families.json", families_record(tasks))
    commit, dirty = _git_info(root)
    dump("metadata.json", {
        "name": config["name"],
        "seed": config["seed"],
        "diagnostic_seed": config["diagnostic_seed"],
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "created": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "rows": {"tasks": len(tasks_df), "students": len(students_df),
                 "responses": len(responses)},
        "tasks_by_split": tasks_df["split"].value_counts().sort_index().to_dict(),
        "responses_by_split": responses["split"].value_counts().sort_index().to_dict(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "pyarrow", "networkx", "pyyaml")},
    })
    return out


def load_dataset(path):
    path = Path(path)
    return (pd.read_parquet(path / "tasks.parquet"),
            pd.read_parquet(path / "students.parquet"),
            pd.read_parquet(path / "responses.parquet"))


if __name__ == "__main__":
    import sys
    print(build_dataset(sys.argv[1] if len(sys.argv) > 1 else ROOT / "configs" / "frcsub_v1.yaml"))
