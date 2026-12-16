"""Connection between the web API and the existing `twins` package."""
import json
import random
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path

import pandas as pd

from twins.bugs import BUGS, FALLBACK
from twins.fraction import grade, parse, to_text, value
from twins.nn.generate import generate_batch
from twins.nn.serialize import completion_text, grade_output, parse_output, prompt_text, state_bits
from twins.nn.serialize import trace_segments
from twins.nn.train import load_model
from twins.nn.twin import TwinInputError, parse_task
from twins.skills import (DIFFICULTY_RANK, PREREQUISITES, SKILLS, STATE_IDS, STATE_SKILLS,
                          TRANSITIONS)
from twins.solver import EXACT_FORM_KINDS, enumerate_outcomes, solve_consistent

STUDENTS_PER_SIMULATION = 5
NUMBER = re.compile(r"^\d+( \d+/\d+)?$|^\d+/\d+$")


class TaskError(ValueError):
    """Invalid task input; `code` is a short identifier the frontend translates."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


@dataclass
class Step:
    expression: str
    skill: str | None
    bug_id: str | None


@dataclass
class Answer:
    answer: str | None
    grade: str
    explained: bool
    steps: list


def normalize_task(text):
    """Accepts '-', '−' and '–' and any amount of whitespace; returns the parser's format."""
    text = re.sub(r"[−–]", "-", text.strip())
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    text = re.sub(r"\s*,\s*", " , ", text)
    text = re.sub(r"\s*=\s*", " = ", text)
    return re.sub(r"\s+", " ", text).strip()


def _operands(text):
    """Operand strings of a task, or None for task kinds with their own syntax."""
    low = text.lower()
    if low.startswith("skrati"):
        return [text[len("skrati"):].strip()]
    if low.startswith(("prosiri", "proširi")):
        return [part.strip() for part in text.split(None, 1)[-1].split(",")]
    if low.startswith("pozajmi"):
        return [text[len("pozajmi"):].strip()]
    if "?" in text:
        match = re.fullmatch(r"(\d+) = \?/(\d+)", text)
        if not match:
            raise TaskError("unreadable_task")
        if int(match.group(2)) == 0:
            raise TaskError("zero_denominator")
        return []
    return text.split(" - ")


def read_task(text):
    """Validates the input and builds the task with the existing parser."""
    normalized = normalize_task(text)
    if not normalized:
        raise TaskError("empty_task")
    operands = _operands(normalized)
    for operand in operands:
        if not NUMBER.match(operand):
            raise TaskError("unreadable_task")
        if re.search(r"/0+$", operand):
            raise TaskError("zero_denominator")
    if len(operands) == 2 and " - " in normalized and value(parse(operands[0])) < value(parse(operands[1])):
        raise TaskError("negative_result")
    try:
        return normalized, parse_task(normalized)
    except TwinInputError:
        raise TaskError("unsupported_task") from None


class TwinService:
    def __init__(self, model_dir, dataset_dir, device=None):
        model_dir = Path(model_dir)
        if not (model_dir / "model.pt").exists():
            raise SystemExit(f"Model not found: expected {model_dir / 'model.pt'}. "
                             "Train it with scripts/train_twin.py or copy it to that folder.")
        self.model, self.tokenizer = load_model(model_dir, device=device)
        self.training_range = _training_range(Path(dataset_dir))
        # One model instance is shared by all requests; generation must not interleave.
        self._lock = threading.Lock()
        self.solving_states = lru_cache(maxsize=256)(self._solving_states)

    # ------------------------------------------------------------ knowledge space

    @staticmethod
    def knowledge_space():
        return {
            "skills": [{"id": skill, "rank": DIFFICULTY_RANK[skill],
                        "prerequisites": sorted(a for a, b in PREREQUISITES if b == skill)}
                       for skill in SKILLS],
            "states": [{"id": state, "skills": sorted(STATE_SKILLS[state])} for state in STATE_IDS],
            "transitions": [{"source": a, "target": b, "skill": skill} for a, b, skill in TRANSITIONS],
        }

    # ------------------------------------------------------------ simulation

    def _generate(self, prompts, mode):
        with self._lock:
            return generate_batch(self.model, self.tokenizer, prompts, mode=mode,
                                  seed=random.randrange(2**31))

    def _check_length(self, prompt):
        if len(self.tokenizer.encode(prompt)) + 20 > self.model.config.context:
            raise TaskError("task_too_long")

    def simulate(self, state_id, task):
        skills = STATE_SKILLS[state_id]
        prompt = prompt_text(state_bits(skills), task)
        self._check_length(prompt)
        outputs = self._generate([prompt] * STUDENTS_PER_SIMULATION, "sample")
        explanations = explained_traces(task, skills)
        return [_answer(task, output, explanations.get(output)) for output in outputs]

    def _solving_states(self, normalized_task):
        _, task = read_task(normalized_task)
        prompts = [prompt_text(state_bits(STATE_SKILLS[s]), task) for s in STATE_IDS]
        self._check_length(prompts[-1])
        outputs = self._generate(prompts, "greedy")
        return tuple(s for s, output in zip(STATE_IDS, outputs)
                     if grade_output(task, *parse_output(output)))

    def outside_training_range(self, task):
        return not _within_range(task, self.training_range)


def explained_traces(task, skills):
    """Solver traces for every bug combination of the state, with skill and bug per step.

    Same combinations as twins.nn.twin.possible_traces, but kept per step so a network
    trace that matches can be explained step by step.
    """
    traces = {}
    for choice, _ in enumerate_outcomes(task, skills):
        for variant in [choice] + [{**choice, skill: FALLBACK.id} for skill in choice]:
            solution = solve_consistent(task, skills, variant)
            segments, appended = trace_segments(solution.trace, to_text(solution.answer))
            steps = [_step_meaning(step, skills) for step in solution.trace]
            if appended:
                steps.append((None, None))
            traces.setdefault(completion_text(segments), steps)
    return traces


def _step_meaning(step, skills):
    needed = step["skill"].split(",")
    rule = step["rule"]
    if rule == "correct":
        return needed[-1], None
    if rule in BUGS:
        return BUGS[rule].skill, rule
    missing = next(skill for skill in needed if skill not in skills)
    return missing, f"{missing}_{FALLBACK.id}"


def _answer(task, output, meanings):
    steps, answer = parse_output(output)
    explained = meanings is not None
    meanings = meanings if explained else [(None, None)] * len(steps)
    return Answer(
        answer=answer,
        grade=_grade(task, steps, answer),
        explained=explained,
        steps=[Step(expression, skill, bug) for expression, (skill, bug) in zip(steps, meanings)],
    )


def _grade(task, steps, answer):
    if answer is None:
        return "unreadable"
    if grade_output(task, steps, answer):
        return "correct"
    result = grade(parse(answer), task.correct, exact=task.kind in EXACT_FORM_KINDS)
    return "not_reduced" if result["value_ok"] and not result["form_ok"] else "incorrect"


def _training_range(dataset_dir):
    """Largest numbers the network saw in training, per task kind, plus the config limits."""
    tasks = pd.read_parquet(dataset_dir / "tasks.parquet")
    train = tasks[tasks["split"] == "train"]
    limits = json.loads((dataset_dir / "metadata.json").read_text(encoding="utf-8"))["limits"] or {}
    ranges = {}
    for kind, part in train.groupby("kind"):
        wholes = pd.concat([part["w1"], part["w2"]]).dropna()
        denominators = pd.concat([part["d1"], part["d2"]]).dropna()
        ranges[kind] = {"whole": int(wholes.max()), "denominator": int(denominators.max())}
    return {"kinds": ranges, "limits": limits}


def _within_range(task, training_range):
    kind_range = training_range["kinds"].get(task.kind)
    if kind_range is None:
        return False
    limits = training_range["limits"]
    numbers = [task.a] + ([task.b] if task.b is not None else [])
    if any(x.w > kind_range["whole"] or x.d > kind_range["denominator"] for x in numbers):
        return False
    if task.kind in ("subtract", "expand") and task.b is not None and task.a.n and task.b.n \
            and task.a.d != task.b.d:
        common = task.a.d * task.b.d // gcd(task.a.d, task.b.d)
        if common > limits.get("max_common_denominator", common):
            return False
    if task.kind == "convert" and task.a.w * task.b.d > limits.get("max_convert_product", 10**9):
        return False
    return True
