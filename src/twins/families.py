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


# ---------------------------------------------------------------- familije FS01–FS15 i DP1–DP3

def task_is_valid(task, allow_zero=False):
    """Opšta pravila: rezultat pozitivan (ili ≥ 0 kad je dozvoljeno) i važi konjunktivno pravilo."""
    if task.kind == "subtract":
        result = value(task.correct)
        if result < 0 or (result == 0 and not allow_zero):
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


def _unit(x):
    return x % 10


# Sampleri koje koriste dijagnostički zadaci D1–D8 (logika ista kao u prvoj verziji).

def sample_same_denominator(rng, nums):
    """Dva prava razlomka sa istim imeniocem (D7)."""
    lo, hi = nums["denominators"]
    d = _int(rng, max(lo, 3), hi)
    n1, n2 = _int(rng, 1, d - 1), _int(rng, 1, d - 1)
    return "subtract", (0, n1, d), (0, n2, d)


def sample_column_borrow(rng, nums):
    """Dvocifreni brojioci sa istim imeniocem (D6)."""
    lo, hi = nums["f2_numerators"]
    n1, n2 = _int(rng, lo, hi), _int(rng, lo, hi)
    d = _int(rng, max(n1, n2) + 1, nums["f2_denominator_max"])
    return "subtract", (0, n1, d), (0, n2, d)


def sample_mixed_minus_whole(rng, nums):
    """Mešoviti broj minus ceo broj (D2)."""
    n1, d1 = _proper(rng, nums)
    w1 = _whole(rng, nums)
    w2 = _int(rng, 1, w1)
    return "subtract", (w1, n1, d1), (w2, 0, 1)


def sample_simplify_before(rng, nums):
    """Prvi razlomak se skraćuje na imenilac drugog (D3 i DP3)."""
    lo, hi = nums["denominators"]
    d2 = _int(rng, lo, hi // 2)
    k = _int(rng, 2, max(2, hi // d2))
    m, n2 = _int(rng, 1, d2 - 1), _int(rng, 1, d2 - 1)
    return "subtract", (0, m * k, d2 * k), (0, n2, d2)


def _reduced_inputs(task):
    parts = [task.a] + ([task.b] if task.b is not None else [])
    return all(x.n == 0 or (gcd(x.n, x.d) == 1 and x.n < x.d) for x in parts)


# Struktura originalnog zadatka: tip umanjenika, tip umanjioca i da li su imenioci isti.

OPERAND_TYPES = {
    "ceo": "ceo broj",
    "pravi": "pravi razlomak",
    "nepravi": "nepravi razlomak",
    "mešoviti": "mešoviti broj",
    "mešoviti-nepravi": "mešoviti broj sa nepravim razlomljenim delom",
}


@dataclass(frozen=True)
class Structure:
    origin: str        # originalni FrcSub zadatak, npr. "Z4"
    minuend: str       # tip umanjenika (ključ iz OPERAND_TYPES)
    subtrahend: str    # tip umanjioca
    same: bool | None  # isti imenioci (None kad je jedan operand ceo broj)

    def describe(self):
        text = f"{self.minuend} − {self.subtrahend}"
        if self.same is not None:
            text += ", isti imenioci" if self.same else ", različiti imenioci"
        return text


def _denominator(rng, nums):
    lo, hi = nums["denominators"]
    return _int(rng, lo, hi)


def _operand(rng, nums, kind, d, max_whole=None):
    """Broj zadatog tipa sa imeniocem d (ceo deo do max_whole)."""
    hi = max_whole if max_whole is not None else nums["wholes"][1]
    lo = nums["wholes"][0]
    if kind == "ceo":
        return (_int(rng, lo, max(lo, hi)), 0, 1)
    if kind == "pravi":
        return (0, _int(rng, 1, d - 1), d)
    if kind == "nepravi":
        return (0, _int(rng, d + 1, 2 * d - 1), d)
    if kind == "mešoviti":
        return (_int(rng, lo, max(lo, hi)), _int(rng, 1, d - 1), d)
    if kind == "mešoviti-nepravi":
        return (_int(rng, lo, max(lo, hi)), _int(rng, d + 1, 2 * d - 1), d)
    raise ValueError(kind)


def sample_structure(structure, rng, nums):
    """Nasumični brojevi zadate strukture; umanjilac nema veći ceo deo od umanjenika."""
    d1 = _denominator(rng, nums)
    d2 = d1 if structure.same else _denominator(rng, nums)
    if structure.same is False:
        while d2 == d1:
            d2 = _denominator(rng, nums)
    a = _operand(rng, nums, structure.minuend, d1)
    b = _operand(rng, nums, structure.subtrahend, d2, max_whole=max(a[0], nums["wholes"][0]))
    return "subtract", a, b


@dataclass
class Family:
    id: str
    description: str
    example: str
    sources: list             # originalni FrcSub zadaci (Z-oznake), prazno za DP familije
    target: set               # Q-red koji rešavač mora da dobije za svaku instancu
    reason: str               # zašto je familija uključena
    source: str
    q_frcsub: set | None = None                          # Q-red originala u FrcSub Q-matrici
    structures: list = field(default_factory=list)        # strukture originala (FS familije)
    sampler: Callable | None = None                        # (rng, numbers) -> (kind, a, b), DP familije
    check: Callable = lambda task: True                    # dodatni uslovi familije
    condition: str = ""                                    # uslovi u rečima (za prikaz)
    numbers: str = "numbers"                               # ključ opsega u configu

    def sample(self, rng, nums):
        if self.sampler is not None:
            return self.sampler(rng, nums)
        structure = self.structures[int(rng.integers(len(self.structures)))]
        return sample_structure(structure, rng, nums)

    def accepts(self, task):
        return (set(task.q) == self.target and self.check(task)
                and task_is_valid(task, allow_zero=True))

    def structure_text(self):
        if self.structures:
            return "; ".join(f"{s.origin}: {s.describe()}" for s in self.structures)
        return self.condition


def _q(*skills):
    return set(skills)


def _fs(fid, sources, example, structures, q_frcsub, target=None, description=""):
    target = q_frcsub if target is None else target
    return Family(
        id=fid, description=description, example=example, sources=sources,
        target=set(target), q_frcsub=set(q_frcsub),
        reason=f"tip zadatka iz FrcSub-a ({', '.join(sources)})",
        source=f"FrcSub, zadaci {', '.join(s[1:] for s in sources)}",
        structures=structures,
    )


S = Structure
FS_FAMILIES = [
    _fs("FS01", ["Z1"], "5/3 − 3/4", [S("Z1", "nepravi", "pravi", False)],
        _q("V4", "V6", "V7"), description="nepravi − pravi razlomak, različiti imenioci"),
    _fs("FS02", ["Z2", "Z3"], "3/4 − 3/8",
        [S("Z2", "pravi", "pravi", False), S("Z3", "pravi", "pravi", False)],
        _q("V4", "V7"), description="pravi razlomci, različiti imenioci"),
    _fs("FS03", ["Z4", "Z20"], "3 1/2 − 2 3/2",
        [S("Z4", "mešoviti", "mešoviti-nepravi", True), S("Z20", "mešoviti", "mešoviti-nepravi", True)],
        _q("V2", "V3", "V5", "V7"), description="umanjilac sa nepravim delom, pozajmljivanje"),
    _fs("FS04", ["Z5"], "4 3/5 − 3 4/10", [S("Z5", "mešoviti", "mešoviti", False)],
        _q("V2", "V4", "V7", "V8"), description="mešoviti brojevi, različiti imenioci, skrativ rezultat"),
    _fs("FS05", ["Z6", "Z8"], "6/7 − 4/7",
        [S("Z6", "pravi", "pravi", True), S("Z8", "pravi", "pravi", True)],
        _q("V7"), description="pravi razlomci, isti imenilac"),
    _fs("FS06", ["Z7"], "3 − 2 1/5", [S("Z7", "ceo", "mešoviti", None)],
        _q("V1", "V2", "V7"), description="ceo broj − mešoviti broj"),
    _fs("FS07", ["Z9"], "3 7/8 − 2", [S("Z9", "mešoviti", "ceo", None)],
        _q("V2"), description="mešoviti broj − ceo broj"),
    _fs("FS08", ["Z10"], "4 4/12 − 2 7/12", [S("Z10", "mešoviti", "mešoviti", True)],
        _q("V2", "V5", "V7", "V8"), description="pozajmljivanje i skrativ rezultat"),
    _fs("FS09", ["Z11", "Z17"], "7 3/5 − 4/5", [S("Z17", "mešoviti", "pravi", True)],
        _q("V2", "V5", "V7"), description="mešoviti − pravi razlomak, pozajmljivanje"),
    _fs("FS10", ["Z12"], "11/8 − 1/8", [S("Z12", "nepravi", "pravi", True)],
        _q("V7", "V8"), description="nepravi − pravi razlomak, skrativ rezultat"),
    _fs("FS11", ["Z13"], "3 3/8 − 2 5/6", [S("Z13", "mešoviti", "mešoviti", False)],
        _q("V2", "V4", "V5", "V7"), description="različiti imenioci, pa pozajmljivanje"),
    _fs("FS12", ["Z14", "Z16"], "3 4/5 − 3 2/5",
        [S("Z14", "mešoviti", "mešoviti", True), S("Z16", "mešoviti", "mešoviti", True)],
        _q("V2", "V7"), description="mešoviti brojevi, isti imenilac, bez pozajmljivanja"),
    _fs("FS13", ["Z15"], "2 − 1/3", [S("Z15", "ceo", "pravi", None)],
        _q("V1", "V7"), description="ceo broj − pravi razlomak"),
    _fs("FS14", ["Z18"], "4 1/10 − 2 8/10", [S("Z18", "mešoviti", "mešoviti", True)],
        _q("V2", "V5", "V6", "V7"), description="pozajmljivanje celine, pa između cifara"),
    _fs("FS15", ["Z19"], "4 − 1 4/3", [S("Z19", "ceo", "mešoviti-nepravi", None)],
        _q("V1", "V2", "V3", "V5", "V7"), target=_q("V1", "V2", "V3", "V7"),
        description="ceo broj − mešoviti broj sa nepravim delom"),
]
for _family in FS_FAMILIES:
    _family.condition = _family.structure_text()
FS_FAMILIES[8].reason += "; struktura Z11 nije uključena (posle sređivanja umanjioca traži V3, a ne V5)"
FS_FAMILIES[14].reason += "; Q iz rešavača, bez V5 (ceo broj se piše kao 3 3/3, pa pozajmljivanje nije potrebno)"


def sample_dp1(rng, nums):
    """Ceo broj kao razlomak sa zadatim imeniocem."""
    return "convert", (_whole(rng, nums), 0, 1), (0, 0, _denominator(rng, nums))


def sample_dp2(rng, nums):
    """Isti imenilac, dvocifren umanjenik, pozajmica između cifara."""
    d = _int(rng, *nums["denominators"])
    n1 = _int(rng, nums["numerators"][0], min(nums["numerators"][1], d - 1))
    n2 = _int(rng, 1, n1 - 1)
    return "subtract", (0, n1, d), (0, n2, d)


DP_FAMILIES = [
    Family("DP1", "ceo broj kao razlomak", "Napiši 3 kao razlomak sa imeniocem 4", [],
           _q("V1"), "pokriva prelaze ∅ → {V1} i {V2} → {V1, V2}",
           "dopunska familija (ekspertski prostor znanja, V1)", sampler=sample_dp1,
           condition="ceo broj i zadati imenilac; odgovor se ne skraćuje"),
    Family("DP2", "pozajmljivanje između cifara", "15/17 − 8/17", [],
           _q("V6", "V7"), "pokriva prelaze u kojima se dodaje V6 (učenik nema V4 ni V5)",
           "dopunska familija (ekspertski prostor znanja, V6)", sampler=sample_dp2,
           check=lambda t: t.a.n >= 10 and _unit(t.a.n) < _unit(t.b.n),
           condition="isti imenilac 11–20, dvocifren umanjenik, jedinica umanjenika < jedinice umanjioca, rezultat neskrativ",
           numbers="DP2"),
    Family("DP3", "skraćivanje pre oduzimanja", "6/9 − 1/3", [],
           _q("V3", "V7"), "pokriva prelaze u kojima se dodaje V3 (učenik nema V5)",
           "dopunska familija (ekspertski prostor znanja, V3)", sampler=sample_simplify_before,
           check=lambda t: gcd(t.b.n, t.b.d) == 1,
           condition="prvi razlomak se skraćuje na imenilac drugog, rezultat neskrativ; traži se međukorak"),
]

FAMILIES = FS_FAMILIES + DP_FAMILIES
FAMILY_BY_ID = {f.id: f for f in FAMILIES}

# Kojoj FS familiji pripada svaki originalni FrcSub zadatak.
FRCSUB_FAMILY = {z: f.id for f in FS_FAMILIES for z in f.sources}


def within_limits(task, limits):
    """Da li zadatak poštuje granice iz configa (ako ih nema, uvek da).

    max_common_denominator: zajednički imenilac (NZS) kod različitih imenilaca
    (oduzimanje i proširivanje); max_convert_product: kod "convert" proizvod celog
    broja i zadatog imenioca (brojilac odgovora).
    """
    if not limits:
        return True
    cap = limits.get("max_common_denominator")
    if cap is not None and task.kind in ("subtract", "expand") and task.b is not None:
        a, b = task.a, task.b
        if a.n != 0 and b.n != 0 and a.d != b.d and a.d * b.d // gcd(a.d, b.d) > cap:
            return False
    product = limits.get("max_convert_product")
    if product is not None and task.kind == "convert" and task.a.w * task.b.d > product:
        return False
    return True


def generate_family(family, rng, numbers, count, exclude=(), max_attempts=20000, limits=None):
    """Do `count` jedinstvenih zadataka familije (ili koliko prostor dozvoljava)."""
    tasks, seen, rejected = [], set(exclude), set()
    attempts = 0
    while len(tasks) < count and attempts < max_attempts:
        attempts += 1
        kind, a, b = family.sample(rng, numbers)
        text = task_text(kind, Number(*a), Number(*b) if b is not None else None)
        if text in seen or text in rejected:
            continue
        task = make_task(family.id, kind, a, b)
        if not within_limits(task, limits) or not family.accepts(task):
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
    "V1": _sample_d1, "V2": sample_mixed_minus_whole, "V3": sample_simplify_before,
    "V4": _sample_d4, "V5": _sample_d5, "V6": sample_column_borrow,
    "V7": sample_same_denominator, "V8": _sample_d8,
}


def _diagnostic_shape_ok(task, skill):
    """Pravila oblika dijagnostičkog zadatka (bez provere konjunktivnog pravila)."""
    allowed = {skill} | prerequisite_closure(skill)
    if skill not in task.q or not task.q <= allowed:
        return False
    if task.kind == "expand" and (task.a.d % task.b.d == 0 or gcd(task.a.n, task.a.d) != 1):
        return False
    if task.kind == "borrow" and gcd(task.a.n, task.a.d) != 1:
        return False
    if task.kind == "subtract" and skill != "V3" and not _reduced_inputs(task):
        return False
    return True


def _diagnostic_ok(task, skill):
    return _diagnostic_shape_ok(task, skill) and task_is_valid(task)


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


# ---------------------------------------------------------------- trening familije dijagnostičkih vrsta (v2)

def _dg(fid, kind, skill, example, sampler, target, description):
    return Family(
        id=fid, description=description, example=example, sources=[], target=set(target),
        reason=f"vrsta zadatka iz dijagnostičkog testa ({kind}), da se uči i ona",
        source=f"dijagnostički test, pravilo zadatka za {skill}", sampler=sampler,
        check=lambda task, skill=skill: _diagnostic_shape_ok(task, skill),
        condition=f"isto pravilo kao dijagnostički zadatak za {skill}",
    )


DG_FAMILIES = [
    _dg("DG1", "reduce", "V8", "Skrati 6/9", _sample_d8, {"V8"}, "skrati razlomak"),
    _dg("DG2", "expand", "V4", "Proširi 1/4 na zajednički imenilac sa 1/6", _sample_d4, {"V4"},
        "proširi na zajednički imenilac"),
    _dg("DG3", "borrow", "V5", "Napiši 4 1/3 tako da ceo deo bude za 1 manji", _sample_d5, {"V5"},
        "pozajmi celinu"),
    _dg("DG4", "subtract", "V6", "45/61 − 28/61", sample_column_borrow, {"V6", "V7"},
        "dvocifreni brojioci, isti imenilac do 99"),
]

ALL_FAMILIES = FAMILIES + DG_FAMILIES
ALL_FAMILY_BY_ID = {f.id: f for f in ALL_FAMILIES}


def families_for(config):
    """Familije iz configa (ključ "families"); bez njega 18 familija iz v1."""
    names = config.get("families")
    if not names:
        return list(FAMILIES)
    return [ALL_FAMILY_BY_ID[name] for name in names]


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
