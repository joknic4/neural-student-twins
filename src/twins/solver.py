"""Rešavač sa pravilima: korak po korak, uz trag i primenjene greške.

Strategija je lista koraka. Za svaki korak rešavač proverava da li je potreban
(nad trenutnim, možda pogrešnim međurezultatom) i da li učenik ima veštinu:

    korak nije potreban            -> preskoči (vrednosti se samo prenose)
    korak potreban, veština ima    -> ispravno pravilo
    korak potreban, veština fali   -> greška koju je učenik izabrao za tu veštinu

U v1 postoji samo strategija B (odvajanje celog i razlomačkog dela).
"""
from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import gcd

from .bugs import BUGS, BUGS_BY_SKILL, FALLBACK, improper_mixed_operand, reduce_before_applies
from .fraction import Number, canonical, grade, is_reduced_form, make, to_text, value
from .skills import SKILLS


@dataclass(frozen=True)
class WorkState:
    kind: str
    w1: int
    n1: int
    d1: int
    w2: int = 0
    n2: int = 0
    d2: int = 1
    rn: int | None = None
    rd: int | None = None
    result: Number | None = None
    intermediate: Number | None = None
    separated: bool = False


def raw_text(w, n, d):
    """Zapis međurezultata bez normalizacije (npr. '3 5/4' ili '2/(-4)')."""
    den = f"({d})" if d < 0 else str(d)
    if n == 0:
        return str(w)
    if w == 0:
        return f"{n}/{den}"
    return f"{w} {n}/{den}"


def state_text(s):
    if s.result is not None:
        return to_text(s.result)
    if s.kind == "subtract":
        if s.rn is not None:
            fraction = raw_text(0, s.rn, s.rd)
            if s.w1 == 0 and s.w2 == 0:
                return fraction
            wholes = str(s.w1) if s.w2 == 0 else f"({s.w1} − {s.w2})"
            return f"{wholes} + {fraction}"
        if s.separated:
            return (f"({s.w1} − {s.w2}) + ({raw_text(0, s.n1, s.d1)}"
                    f" − {raw_text(0, s.n2, s.d2)})")
        return f"{raw_text(s.w1, s.n1, s.d1)} − {raw_text(s.w2, s.n2, s.d2)}"
    if s.kind == "expand":
        return f"{raw_text(0, s.n1, s.d1)} i {raw_text(0, s.n2, s.d2)}"
    if s.kind == "convert":
        return f"{s.w1} = ?/{s.d2}"
    return raw_text(s.w1, s.n1, s.d1)


# ---------------------------------------------------------------- koraci strategije B

def _lcm(a, b):
    return a * b // gcd(a, b)


def needs_column_borrow(a, b):
    """Da li a − b (a >= b, a dvocifren ili više) traži pozajmicu između cifara."""
    if a < 10 or a < b:
        return False
    da = [int(c) for c in str(a)][::-1]
    db = [int(c) for c in str(b)][::-1]
    return any(x < y for x, y in zip(da, db))


def _fraction_less(s):
    return Fraction(s.n1, s.d1) < Fraction(s.n2, s.d2)


class Step:
    """Jedan korak strategije: naziv, veštine koje traži i ispravno pravilo."""

    name = ""
    label = ""

    def skills(self, s):
        """Lista veština koje korak traži u stanju s (prazna = korak nije potreban)."""
        return []

    def rule(self, s):
        return s

    def carry(self, s):
        """Šta se dešava kad korak nije potreban (prenos vrednosti)."""
        return s


class SeparateWholes(Step):
    name, label = "separate_wholes", "odvoji cele delove"

    def skills(self, s):
        mixed = (s.w1 != 0 and s.n1 != 0) or (s.w2 != 0 and s.n2 != 0)
        return ["V2"] if mixed else []

    def rule(self, s):
        return replace(s, separated=True)


class ConvertWhole(Step):
    name, label = "convert_whole", "ceo broj u razlomak"

    def skills(self, s):
        return ["V1"] if (s.n1 == 0 and s.n2 != 0 and s.w1 > 0) else []

    def rule(self, s):
        # Jedna celina postaje d2/d2: 2 − 1/3 -> 1 3/3 − 1/3.
        return replace(s, w1=s.w1 - 1, n1=s.d2, d1=s.d2)


class SimplifyBefore(Step):
    """V3: (a) skraćivanje prvog razlomka na imenilac drugog (6/8 − 1/4 -> 3/4 − 1/4) ili
    (b) sređivanje nepravog razlomljenog dela mešovitog umanjioca (2 3/2 -> 3 1/2).
    Međukorak je skraćeni prvi razlomak, odnosno sređeni umanjilac."""

    name, label = "simplify_before", "pojednostavi pre oduzimanja"

    def skills(self, s):
        return ["V3"] if (improper_mixed_operand(s) or reduce_before_applies(s)) else []

    def rule(self, s):
        side = improper_mixed_operand(s)
        if side == 2:
            w, n = s.w2 + s.n2 // s.d2, s.n2 % s.d2
            return replace(s, w2=w, n2=n, intermediate=Number(w, n, s.d2 if n else 1))
        k = s.d1 // s.d2
        return replace(s, n1=s.n1 // k, d1=s.d2, intermediate=Number(0, s.n1 // k, s.d2))


class CommonDenominator(Step):
    name, label = "common_denominator", "zajednički imenilac"

    def skills(self, s):
        return ["V4"] if (s.n1 != 0 and s.n2 != 0 and s.d1 != s.d2) else []

    def rule(self, s):
        d = _lcm(s.d1, s.d2)
        return replace(s, n1=s.n1 * (d // s.d1), d1=d, n2=s.n2 * (d // s.d2), d2=d)


class BorrowWhole(Step):
    name, label = "borrow_whole", "pozajmi celinu"

    def skills(self, s):
        if s.n2 == 0 or s.w1 <= 0 or s.d1 <= 0 or s.d2 <= 0:
            return []
        return ["V5"] if _fraction_less(s) else []

    def rule(self, s):
        while s.w1 > 0 and _fraction_less(s):
            s = replace(s, w1=s.w1 - 1, n1=s.n1 + s.d1)
        return s


class SubtractNumerators(Step):
    name, label = "subtract_numerators", "oduzmi brojioce"

    def skills(self, s):
        if s.n2 == 0:
            return []
        return ["V7", "V6"] if needs_column_borrow(s.n1, s.n2) else ["V7"]

    def rule(self, s):
        d = s.d2 if s.n1 == 0 else s.d1
        return replace(s, rn=s.n1 - s.n2, rd=d)

    def carry(self, s):
        return replace(s, rn=s.n1, rd=s.d1)


class SubtractWholes(Step):
    """Oduzimanje celih delova je aritmetika celih brojeva; V2 se beleži u koraku 1."""

    name, label = "subtract_wholes", "oduzmi cele delove"

    def rule(self, s):
        return replace(s, result=make(s.w1 - s.w2, s.rn, s.rd))

    carry = rule


class ReduceResult(Step):
    name, label = "reduce_result", "skrati rezultat"

    def skills(self, s):
        return [] if is_reduced_form(s.result) else ["V8"]

    def rule(self, s):
        return replace(s, result=canonical(value(s.result)))


# Ostale vrste zadataka (dijagnostički D1, D4, D5, D8).

class ConvertNumber(Step):
    name, label = "convert_number", "ceo broj u razlomak"

    def skills(self, s):
        return ["V1"]

    def rule(self, s):
        return replace(s, result=Number(0, s.w1 * s.d2, s.d2))


class ExpandFraction(Step):
    name, label = "expand_fraction", "proširi na zajednički imenilac"

    def skills(self, s):
        return ["V4"]

    def rule(self, s):
        d = _lcm(s.d1, s.d2)
        return replace(s, result=Number(0, s.n1 * (d // s.d1), d))


class BorrowNumber(Step):
    name, label = "borrow_number", "pozajmi celinu"

    def skills(self, s):
        return ["V5"]

    def rule(self, s):
        return replace(s, result=Number(s.w1 - 1, s.n1 + s.d1, s.d1))

    def carry(self, s):
        return s


class ReduceNumber(Step):
    name, label = "reduce_number", "skrati razlomak"

    def skills(self, s):
        return ["V8"]

    def rule(self, s):
        g = gcd(s.n1, s.d1)
        return replace(s, result=Number(0, s.n1 // g, s.d1 // g))


STRATEGIES = {
    "B": {
        "subtract": [SeparateWholes(), ConvertWhole(), SimplifyBefore(), CommonDenominator(),
                     BorrowWhole(), SubtractNumerators(), SubtractWholes(), ReduceResult()],
        "convert": [ConvertNumber()],
        "reduce": [ReduceNumber()],
        "expand": [ExpandFraction()],
        "borrow": [BorrowNumber()],
    },
}

STEP_LABELS = {step.name: step.label
               for steps in STRATEGIES["B"].values() for step in steps}

EXACT_FORM_KINDS = {"convert", "reduce", "expand", "borrow"}


# ---------------------------------------------------------------- rešavanje

@dataclass
class Solution:
    answer: Number
    answer_clean: Number
    intermediate: Number | None
    trace: list = field(default_factory=list)
    used_skills: frozenset = frozenset()
    bugs: list = field(default_factory=list)
    triggered: list = field(default_factory=list)
    slipped: bool = False


def initial_state(task):
    a, b = task.a, task.b
    if b is None:
        return WorkState(task.kind, *a)
    return WorkState(task.kind, *a, *b)


def _finish(s, kind):
    """Rezultat posle poslednjeg koraka (za vrste bez rezultata vraća ulaz)."""
    if s.result is not None:
        return s.result
    if kind == "borrow":
        return Number(s.w1, s.n1, s.d1)
    if kind == "reduce":
        return Number(0, s.n1, s.d1)
    if kind == "expand":
        return Number(0, s.n1, s.d1)
    if kind == "convert":
        return Number(s.w1, 0, 1)
    raise ValueError("rešavanje oduzimanja nije dalo rezultat")


def choose_bug(skill, step, s, bug_choice, correct_state):
    """Greška za veštinu koja fali: izabrana, pa prva primenljiva, pa rezervno pravilo."""
    candidates = BUGS_BY_SKILL.get(skill, [])
    chosen = bug_choice.get(skill) if bug_choice else None
    if chosen == FALLBACK.id:
        return FALLBACK, FALLBACK.apply(s, step.name)
    order = ([BUGS[chosen]] if chosen in BUGS else []) + [b for b in candidates if b.id != chosen]
    for bug in order:
        if bug.when(s, step.name):
            out = bug.apply(s, step.name)
            # Oznaka razdvajanja je samo za prikaz traga, ne utiče na račun.
            if replace(out, separated=False) != replace(correct_state, separated=False):
                return bug, out
    return FALLBACK, FALLBACK.apply(s, step.name)


def solve(task, skills, bug_choice=None, strategy="B", noise=None, rng=None):
    """Reši zadatak kao učenik sa skupom veština `skills`.

    Vraća odgovor, međukorak (za V3), trag, upotrebljene veštine i greške.
    Šum (noise) se poziva posle svakog koraka; u v1 je to NoNoise.
    """
    skills = frozenset(skills)
    steps = STRATEGIES[strategy][task.kind]
    s = initial_state(task)
    trace, bugs, used, triggered = [], [], set(), []
    slipped = False
    for step in steps:
        needed = step.skills(s)
        if not needed:
            s = step.carry(s)
            continue
        used.update(needed)
        missing = [v for v in needed if v not in skills]
        if not missing:
            s = step.rule(s)
            rule = "correct"
        else:
            skill = missing[0]
            triggered.append(skill)
            bug, s = choose_bug(skill, step, s, bug_choice, step.rule(s))
            rule = bug.id
            bugs.append(bug.id if bug is not FALLBACK else f"{skill}_{FALLBACK.id}")
            if bug is FALLBACK:
                s = step.carry(s)
        if noise is not None:
            s, step_slipped = noise.apply(step.name, s, rng)
            slipped = slipped or step_slipped
        trace.append({
            "step": step.name,
            "skill": ",".join(needed),
            "has_skill": not missing,
            "rule": rule,
            "result": state_text(s),
        })
    answer = _finish(s, task.kind)
    return Solution(answer=answer, answer_clean=answer, intermediate=s.intermediate,
                    trace=trace, used_skills=frozenset(used), bugs=bugs,
                    triggered=triggered, slipped=slipped)


def expert_solution(task):
    """Rešenje učenika koji zna svih osam veština (iz njega nastaje Q-red)."""
    return solve(task, SKILLS)


def grade_solution(task, solution):
    return grade(solution.answer, task.correct, solution.intermediate,
                 task.correct_intermediate, exact=task.kind in EXACT_FORM_KINDS)


def enumerate_outcomes(task, skills):
    """Svi mogući ishodi za dato stanje: sve kombinacije grešaka za veštine
    koje se stvarno aktiviraju. Vraća listu (bug_choice, Solution)."""
    skills = frozenset(skills)
    outcomes = []

    def explore(choice):
        solution = solve(task, skills, choice)
        open_skills = [v for v in solution.triggered if v not in choice]
        if not open_skills:
            outcomes.append((dict(choice), solution))
            return
        skill = open_skills[0]
        for bug in BUGS_BY_SKILL.get(skill, [FALLBACK]):
            explore({**choice, skill: bug.id})

    explore({})
    return outcomes


def solve_consistent(task, skills, bug_choice=None, strategy="B", noise=None, rng=None):
    """Rešavanje kao dosledan učenik iz v1 (bez slučajno tačnih odgovora).

    Ako zadatak traži veštinu koju učenik nema, a kombinacija njegovih grešaka
    slučajno da tačan odgovor (npr. 3/5 − 4/10 uz oduzimanje imenilaca daje
    1/5), koristi se najbliža druga kombinacija primenljivih grešaka: ona koja
    menja najmanje izabranih grešaka, a prvo po redosledu kataloga. Slučajno
    tačni odgovori pripadaju modelu šuma (v2).
    """
    skills = frozenset(skills)
    bug_choice = bug_choice or {}
    solution = solve(task, skills, bug_choice, strategy, noise, rng)
    if task.q <= skills or not grade_solution(task, solution)["correct"]:
        return solution
    candidates = []
    for order, (choice, alternative) in enumerate(enumerate_outcomes(task, skills)):
        if grade_solution(task, alternative)["correct"]:
            continue
        changed = sum(1 for v, bug in choice.items() if bug_choice.get(v, bug) != bug)
        candidates.append((changed, order, choice))
    if not candidates:
        # Nijedna kombinacija grešaka iz kataloga ne daje grešku: jedna veština
        # se rešava rezervnim pravilom "preskoči korak".
        for order, (choice, _) in enumerate(enumerate_outcomes(task, skills)):
            for k, skill in enumerate(choice):
                forced = {**choice, skill: FALLBACK.id}
                if not grade_solution(task, solve(task, skills, forced))["correct"]:
                    candidates.append((len(choice) + 1, order * 10 + k, forced))
    if not candidates:
        return solution
    _, _, choice = min(candidates)
    return solve(task, skills, {**bug_choice, **choice}, strategy, noise, rng)
