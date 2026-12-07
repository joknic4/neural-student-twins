"""Šabloni zadataka: familije F1–F12, dijagnostički zadaci D1–D8 i FrcSub 20.

Generisanje radi metodom "izvuci, pa proveri": izvuku se brojevi, pa ako
zadatak ne ispunjava uslove familije, izvlače se ponovo. Q-red se ne piše
ručno: računa ga rešavač kao učenik koji zna svih osam veština.
"""
import re
from dataclasses import dataclass, field
from math import gcd
from pathlib import Path
from typing import Callable

from .fraction import Number, canonical, is_reduced_form, parse, to_text, value
from .skills import SKILLS, STATE_SKILLS, prerequisite_closure
from .solver import enumerate_outcomes, expert_solution, grade_solution, solve_consistent

MINUS = " − "


@dataclass
class Task:
    task_id: str
    family: str
    kind: str
    a: Number
    b: Number | None
    text: str
    q: frozenset
    correct: Number
    correct_intermediate: Number | None = None
    diag_skill: str | None = None
    frcsub_item: str | None = None
    split: str | None = None


def task_text(kind, a, b):
    if kind == "subtract":
        return f"{to_text(a)}{MINUS}{to_text(b)}"
    if kind == "convert":
        return f"Napiši {a.w} kao razlomak sa imeniocem {b.d}"
    if kind == "reduce":
        return f"Skrati {to_text(a)}"
    if kind == "expand":
        return f"Proširi {to_text(a)} na zajednički imenilac sa {to_text(b)}"
    if kind == "borrow":
        return f"Napiši {to_text(a)} tako da ceo deo bude za 1 manji"
    raise ValueError(kind)


def make_task(family, kind, a, b, task_id="", **extra):
    """Pravi zadatak: tačan odgovor, međukorak i Q-red računa rešavač."""
    a = Number(*a)
    b = Number(*b) if b is not None else None
    draft = Task(task_id, family, kind, a, b, task_text(kind, a, b), frozenset(), Number(0, 0, 1))
    expert = expert_solution(draft)
    if kind == "subtract":
        correct = canonical(value(a) - value(b))
        if value(expert.answer) != value(correct) or not is_reduced_form(expert.answer):
            raise AssertionError(f"rešavač nije dobio tačan odgovor za {draft.text}")
    else:
        correct = expert.answer
    draft.q = expert.used_skills
    draft.correct = correct
    draft.correct_intermediate = expert.intermediate if "V3" in draft.q else None
    for key, val in extra.items():
        setattr(draft, key, val)
    return draft


def satisfies_conjunctive_rule(task, states=None):
    """Za svako stanje i svaku kombinaciju grešaka: tačno akko Q ⊆ stanje."""
    states = STATE_SKILLS.values() if states is None else states
    for state in states:
        expected = int(task.q <= state)
        for choice, _ in enumerate_outcomes(task, state):
            solution = solve_consistent(task, state, choice)
            if grade_solution(task, solution)["correct"] != expected:
                return False
    return True


# ---------------------------------------------------------------- familije F1–F12

@dataclass
class Family:
    id: str
    description: str
    example: str
    condition: str
    sample: Callable          # (rng, numbers) -> (kind, a, b)
    check: Callable           # (Task) -> bool, uslovi familije
    target: set               # ciljane veštine (Q-red mora da bude baš ovaj skup)
    source: str
    optional: set = field(default_factory=set)   # ciljane veštine koje smeju da izostanu

    def accepts(self, task):
        q = set(task.q)
        return (q <= self.target and self.target - self.optional <= q
                and self.check(task) and task_is_valid(task))


def task_is_valid(task):
    """Opšta pravila: tačan rezultat pozitivan i važi konjunktivno pravilo."""
    if task.kind == "subtract" and value(task.correct) <= 0:
        return False
    return satisfies_conjunctive_rule(task)


def _int(rng, lo, hi):
    return int(rng.integers(lo, hi + 1))


def _proper(rng, nums, reduced=True):
    lo, hi = nums["denominators"]
    while True:
        d = _int(rng, lo, hi)
        n = _int(rng, 1, d - 1)
        if not reduced or gcd(n, d) == 1:
            return n, d


def _whole(rng, nums):
    return _int(rng, *nums["wholes"])


def _same_denominator(rng, nums):
    lo, hi = nums["denominators"]
    d = _int(rng, max(lo, 3), hi)
    n1, n2 = _int(rng, 1, d - 1), _int(rng, 1, d - 1)
    return n1, n2, d


def _reduced_inputs(task):
    parts = [task.a] + ([task.b] if task.b is not None else [])
    return all(x.n == 0 or (gcd(x.n, x.d) == 1 and x.n < x.d) for x in parts)


def sample_f1(rng, nums):
    n1, n2, d = _same_denominator(rng, nums)
    return "subtract", (0, n1, d), (0, n2, d)


def sample_f2(rng, nums):
    lo, hi = nums["f2_numerators"]
    n1, n2 = _int(rng, lo, hi), _int(rng, lo, hi)
    d = _int(rng, max(n1, n2) + 1, nums["f2_denominator_max"])
    return "subtract", (0, n1, d), (0, n2, d)


def sample_f3(rng, nums):
    n1, d1 = _proper(rng, nums)
    w1 = _whole(rng, nums)
    w2 = _int(rng, 1, w1)
    return "subtract", (w1, n1, d1), (w2, 0, 1)


def sample_f4(rng, nums):
    n1, n2, d = _same_denominator(rng, nums)
    w1 = _whole(rng, nums)
    w2 = _int(rng, 1, w1)
    return "subtract", (w1, n1, d), (w2, n2, d)


def sample_f5(rng, nums):
    n1, n2, d = _same_denominator(rng, nums)
    return "subtract", (_whole(rng, nums), n1, d), (0, n2, d)


def sample_f6(rng, nums):
    n2, d2 = _proper(rng, nums)
    return "subtract", (_whole(rng, nums), 0, 1), (0, n2, d2)


def sample_f7(rng, nums):
    n1, d1 = _proper(rng, nums)
    n2, d2 = _proper(rng, nums)
    return "subtract", (0, n1, d1), (0, n2, d2)


def sample_f9(rng, nums):
    lo, hi = nums["denominators"]
    d2 = _int(rng, lo, hi // 2)
    k = _int(rng, 2, max(2, hi // d2))
    m, n2 = _int(rng, 1, d2 - 1), _int(rng, 1, d2 - 1)
    return "subtract", (0, m * k, d2 * k), (0, n2, d2)


def sample_f10(rng, nums):
    n1, n2, d = _same_denominator(rng, nums)
    w1 = _whole(rng, nums)
    return "subtract", (w1, n1, d), (_int(rng, 0, w1 - 1), n2, d)


def sample_f11(rng, nums):
    n1, d1 = _proper(rng, nums)
    n2, d2 = _proper(rng, nums)
    w1 = _whole(rng, nums)
    return "subtract", (w1, n1, d1), (_int(rng, 1, w1), n2, d2)


def sample_f12(rng, nums):
    n1, d1 = _proper(rng, nums)
    n2, d2 = _proper(rng, nums)
    w1 = _whole(rng, nums)
    return "subtract", (w1, n1, d1), (_int(rng, 0, w1 - 1), n2, d2)


def _unit(x):
    return x % 10


SOURCE_Q = "FrcSub Q-matrica (de la Torre i Douglas 2004)"
SOURCE_PDF = "Ekspertski prostor znanja"

FAMILIES = [
    Family("F1", "isti imenilac", "6/7 − 4/7", "n1 > n2, rezultat neskrativ",
           sample_f1, lambda t: t.a.n > t.b.n and _reduced_inputs(t), {"V7"},
           f"{SOURCE_Q}, zadatak 6"),
    Family("F2", "pozajmljivanje između cifara", "32/37 − 17/37",
           "dvocifreni brojioci, jedinica n1 < jedinica n2",
           sample_f2, lambda t: t.a.n > t.b.n and _unit(t.a.n) < _unit(t.b.n),
           {"V6", "V7"}, f"{SOURCE_PDF}, V6"),
    Family("F3", "mešoviti − ceo", "3 7/8 − 2", "ceo deo umanjioca nije veći od umanjenog",
           sample_f3, _reduced_inputs, {"V2"}, f"{SOURCE_Q}, zadatak 9"),
    Family("F4", "mešoviti − mešoviti", "4 5/7 − 1 2/7", "isti imenilac, n1 ≥ n2",
           sample_f4, lambda t: t.a.n >= t.b.n and _reduced_inputs(t), {"V2", "V7"},
           f"{SOURCE_Q}, zadaci 14 i 16"),
    Family("F5", "mešoviti − razlomak, pozajmljivanje celine", "3 2/5 − 4/5",
           "isti imenilac, n1 < n2", sample_f5,
           lambda t: t.a.n < t.b.n and _reduced_inputs(t), {"V2", "V5", "V7"},
           f"{SOURCE_Q}, zadatak 17"),
    Family("F6", "ceo − razlomak", "2 − 1/3", "umanjeni je ceo broj",
           sample_f6, _reduced_inputs, {"V1", "V7"}, f"{SOURCE_Q}, zadatak 15"),
    Family("F7", "različiti imenioci", "3/4 − 3/8", "d1 ≠ d2",
           sample_f7, lambda t: t.a.d != t.b.d and _reduced_inputs(t), {"V4", "V7"},
           f"{SOURCE_Q}, zadaci 2 i 3"),
    Family("F8", "skraćivanje rezultata", "5/8 − 1/8", "isti imenilac, rezultat skrativ",
           sample_f1, _reduced_inputs, {"V7", "V8"}, f"{SOURCE_Q}, zadatak 12"),
    Family("F9", "skraćivanje pre oduzimanja", "6/8 − 1/4",
           "prvi razlomak skrativ na d2; traži se i međukorak",
           sample_f9, lambda t: gcd(t.b.n, t.b.d) == 1, {"V3", "V7", "V8"},
           f"{SOURCE_PDF}, V3", optional={"V8"}),
    Family("F10", "pozajmljivanje i skraćivanje (F5 + F8)", "4 1/4 − 2 3/4",
           "isti imenilac, n1 < n2, rezultat skrativ", sample_f10,
           lambda t: t.a.n < t.b.n and _reduced_inputs(t), {"V2", "V5", "V7", "V8"},
           f"{SOURCE_Q}, zadatak 10; {SOURCE_PDF}, primer A–D"),
    Family("F11", "mešoviti, različiti imenioci (F4 + F7)", "3 1/2 − 1 1/3",
           "oba broja mešovita, d1 ≠ d2, bez pozajmljivanja", sample_f11,
           lambda t: t.a.d != t.b.d and _reduced_inputs(t), {"V2", "V4", "V7"},
           f"{SOURCE_Q}, zadatak 5"),
    Family("F12", "pozajmljivanje posle zajedničkog imenioca (F5 + F7)", "3 1/3 − 1/2",
           "d1 ≠ d2, posle proširivanja n1 < n2", sample_f12,
           lambda t: t.a.d != t.b.d and _reduced_inputs(t), {"V2", "V4", "V5", "V7"},
           f"{SOURCE_Q}, zadatak 13"),
]

FAMILY_BY_ID = {f.id: f for f in FAMILIES}


def generate_family(family, rng, numbers, count, exclude=(), max_attempts=20000):
    """Do `count` jedinstvenih zadataka familije (ili koliko prostor dozvoljava)."""
    tasks, seen, rejected = [], set(exclude), set()
    attempts = 0
    while len(tasks) < count and attempts < max_attempts:
        attempts += 1
        kind, a, b = family.sample(rng, numbers)
        text = task_text(kind, Number(*a), Number(*b))
        if text in seen or text in rejected:
            continue
        if Number(*a).n >= Number(*a).d and a[1] != 0:
            rejected.add(text)
            continue
        task = make_task(family.id, kind, a, b)
        if not family.accepts(task):
            rejected.add(text)
            continue
        seen.add(text)
        task.task_id = f"{family.id}_{len(tasks):04d}"
        tasks.append(task)
    return tasks


# ---------------------------------------------------------------- dijagnostički D1–D8

# Prvi zadatak svake veštine je primer iz plana; ostali se generišu.
DIAGNOSTIC_FIXED = {
    "V1": ("convert", (2, 0, 1), (0, 0, 3)),
    "V2": ("subtract", (3, 7, 8), (2, 0, 1)),
    "V3": ("subtract", (0, 6, 8), (0, 1, 4)),
    "V4": ("expand", (0, 3, 4), (0, 1, 8)),
    "V5": ("borrow", (3, 2, 5), None),
    "V6": ("subtract", (0, 32, 37), (0, 17, 37)),
    "V7": ("subtract", (0, 6, 7), (0, 4, 7)),
    "V8": ("reduce", (0, 12, 18), None),
}


def _sample_d1(rng, nums):
    lo, hi = nums["denominators"]
    return "convert", (_whole(rng, nums), 0, 1), (0, 0, _int(rng, lo, hi))


def _sample_d4(rng, nums):
    n1, d1 = _proper(rng, nums)
    n2, d2 = _proper(rng, nums)
    return "expand", (0, n1, d1), (0, n2, d2)


def _sample_d5(rng, nums):
    n, d = _proper(rng, nums)
    return "borrow", (_whole(rng, nums), n, d), None


def _sample_d8(rng, nums):
    lo, hi = nums["denominators"]
    d = _int(rng, max(lo, 4), hi)
    return "reduce", (0, _int(rng, 2, d - 1), d), None


DIAGNOSTIC_SAMPLERS = {
    "V1": _sample_d1, "V2": sample_f3, "V3": sample_f9, "V4": _sample_d4,
    "V5": _sample_d5, "V6": sample_f2, "V7": sample_f1, "V8": _sample_d8,
}


def _diagnostic_ok(task, skill):
    allowed = {skill} | prerequisite_closure(skill)
    if skill not in task.q or not task.q <= allowed:
        return False
    if task.kind == "expand" and (task.a.d % task.b.d == 0 or gcd(task.a.n, task.a.d) != 1):
        return False
    if task.kind == "borrow" and gcd(task.a.n, task.a.d) != 1:
        return False
    if task.kind == "subtract" and skill != "V3" and not _reduced_inputs(task):
        return False
    return task_is_valid(task)


def generate_diagnostic(rng, numbers, per_skill, max_attempts=20000):
    tasks = []
    for k, skill in enumerate(SKILLS, 1):
        kind, a, b = DIAGNOSTIC_FIXED[skill]
        chosen = [make_task(f"D{k}", kind, a, b, diag_skill=skill)]
        seen = {chosen[0].text}
        attempts = 0
        while len(chosen) < per_skill and attempts < max_attempts:
            attempts += 1
            kind, a, b = DIAGNOSTIC_SAMPLERS[skill](rng, numbers)
            text = task_text(kind, Number(*a), Number(*b) if b else None)
            if text in seen:
                continue
            seen.add(text)
            task = make_task(f"D{k}", kind, a, b, diag_skill=skill)
            if _diagnostic_ok(task, skill):
                chosen.append(task)
        if len(chosen) < per_skill:
            raise RuntimeError(f"nema dovoljno dijagnostičkih zadataka za {skill}")
        for i, task in enumerate(chosen, 1):
            task.task_id = f"D{k}_{i:02d}"
            task.split = "diagnostic"
        tasks.extend(chosen)
    return tasks


# ---------------------------------------------------------------- FrcSub 20

def load_frcsub_items(path):
    """Učitava 20 FrcSub zadataka iz tabele u data/items_and_skills.md."""
    text = Path(path).read_text(encoding="utf-8")
    section = text.split("## The 20 problems", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if re.match(r"^\|\s*\d+\s*\|", line)]
    items = []
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        number, problem = int(cells[0]), cells[1]
        left, right = [part.strip() for part in problem.split("−")]
        items.append((number, parse(left), parse(right)))
    return items


def generate_frcsub(path):
    tasks = []
    for number, a, b in load_frcsub_items(path):
        task = make_task("FrcSub", "subtract", a, b, task_id=f"FRC_{number:02d}",
                         frcsub_item=f"Z{number}", split="frcsub")
        tasks.append(task)
    return tasks


def q_vector(task):
    return {f"q_{v}": int(v in task.q) for v in SKILLS}
