"""Katalog grešaka: svaka greška je jedan zapis (podatak), ne kod rasut po rešavaču.

Polja when(s, step) i apply(s, step) primaju trenutno stanje rešavanja (WorkState)
i naziv koraka. Greška se primenjuje samo na korak svoje veštine. Rešavač je
smatra primenljivom ako važi when i ako menja rezultat koraka u odnosu na
ispravno pravilo.
"""
from dataclasses import dataclass, replace
from math import gcd
from typing import Callable

from .fraction import Number

SOURCE_PDF = "Ekspertski prostor znanja, katalog grešaka"
SOURCE_TATSUOKA = "Tatsuoka 1984"
SOURCE_BROWN = "Brown i VanLehn 1980"
SOURCE_HOLISTIC = "A Holistic Investigation of Fraction Learning 2024"
SOURCE_SUBTRACTION = "Errors in Children's Subtraction 1981"
SOURCE_DECARLO = "DeCarlo 2011"
SOURCE_FALLBACK = "rezervno pravilo"


@dataclass(frozen=True)
class Bug:
    id: str
    skill: str
    description: str
    example: str
    condition: str
    when: Callable
    apply: Callable
    source: str
    weight: float = 1.0


def _smallest_prime_factor(k):
    p = 2
    while p * p <= k:
        if k % p == 0:
            return p
        p += 1
    return k


# V1: pretvaranje celog broja u razlomak

def _v1_when(s, step):
    return step in ("convert_whole", "convert_number")


def _v1_apply(s, step):
    if step == "convert_number":
        return replace(s, result=Number(0, s.w1, s.d2))
    # Ceo broj ide u brojilac bez množenja: 2 − 1/3 -> 2/3 − 1/3.
    return replace(s, w1=0, n1=s.w1, d1=s.d2)


# V2: razdvajanje celog i razlomačkog dela

def _v2_ignore_whole_when(s, step):
    return step == "separate_wholes" and s.w1 != s.w2


def _v2_ignore_whole_apply(s, step):
    return replace(s, w1=0, w2=0)


def _v2_ignore_fraction_when(s, step):
    return step == "separate_wholes" and s.n1 * s.d2 != s.n2 * s.d1


def _v2_ignore_fraction_apply(s, step):
    return replace(s, n1=0, d1=1, n2=0, d2=1)


# V3: pojednostavljivanje pre oduzimanja
#
# Dva slučaja (FrcSub definicija veštine):
#   (a) prvi razlomak se skraćuje tačno na imenilac drugog: 6/8 − 1/4 -> 3/4 − 1/4;
#   (b) umanjilac je mešoviti broj sa nepravim razlomljenim delom, pa se sređuje:
#       2 3/2 -> 3 1/2.

def improper_mixed_operand(s):
    """2 ako je umanjilac mešoviti broj sa nepravim razlomljenim delom, inače 0.

    Gleda se samo umanjilac: u FrcSub zadacima nepravi deo je uvek tamo, a umanjenik
    namerno dobija oblik 1 3/3 u koraku V1, što nije sređivanje.
    """
    if s.kind != "subtract":
        return 0
    if s.w2 > 0 and s.d2 > 0 and s.n2 >= s.d2:
        return 2
    return 0


def reduce_before_applies(s):
    """Slučaj (a): prvi razlomak može tačno da se skrati na imenilac drugog."""
    if s.n1 <= 0 or s.n2 <= 0 or s.d1 <= 0 or s.d2 <= 0 or s.d1 == s.d2 or s.d1 % s.d2 != 0:
        return False
    return s.n1 % (s.d1 // s.d2) == 0


def _v3_when(s, step):
    return step == "simplify_before"


def _v3_skip_apply(s, step):
    side = improper_mixed_operand(s)
    if side == 2:
        return replace(s, intermediate=Number(s.w2, s.n2, s.d2))
    return replace(s, intermediate=Number(0, s.n1, s.d1))


def _v3_numerator_only_when(s, step):
    return step == "simplify_before" and not improper_mixed_operand(s) and reduce_before_applies(s)


def _v3_numerator_only_apply(s, step):
    k = s.d1 // s.d2
    return replace(s, n1=s.n1 // k, intermediate=Number(0, s.n1 // k, s.d1))


# V4: zajednički imenilac

def _lcm(a, b):
    return a * b // gcd(a, b)


def _v4_subtract_denominators_when(s, step):
    return step == "common_denominator"


def _v4_subtract_denominators_apply(s, step):
    d = s.d1 - s.d2
    return replace(s, d1=d, d2=d)


def _v4_when(s, step):
    return step in ("common_denominator", "expand_fraction")


def _v4_larger_apply(s, step):
    d = max(s.d1, s.d2)
    if step == "expand_fraction":
        return replace(s, result=Number(0, s.n1, d))
    return replace(s, d1=d, d2=d)


def _v4_without_numerator_apply(s, step):
    d = _lcm(s.d1, s.d2)
    if step == "expand_fraction":
        return replace(s, result=Number(0, s.n1, d))
    return replace(s, d1=d, d2=d)


# V5: pozajmljivanje iz celog dela

def _v5_when(s, step):
    return step in ("borrow_whole", "borrow_number")


def _v5_no_decrement_apply(s, step):
    if step == "borrow_number":
        return replace(s, result=Number(s.w1, s.n1 + s.d1, s.d1))
    return replace(s, n1=s.n1 + s.d1)


def _v5_add_ten_when(s, step):
    return _v5_when(s, step) and s.d1 != 10


def _v5_add_ten_apply(s, step):
    if step == "borrow_number":
        return replace(s, result=Number(s.w1 - 1, s.n1 + 10, s.d1))
    return replace(s, w1=s.w1 - 1, n1=s.n1 + 10)


def _v5_swap_when(s, step):
    return step == "borrow_whole" and s.d1 == s.d2


def _v5_swap_apply(s, step):
    return replace(s, n1=s.n2, n2=s.n1)


# V6: pozajmljivanje između cifara

def _digits(x):
    return [int(c) for c in str(x)][::-1]


def column_difference_without_borrow(a, b):
    """U svakoj koloni manja cifra od veće: 32 − 17 -> 25."""
    da, db = _digits(a), _digits(b)
    db += [0] * (len(da) - len(db))
    da += [0] * (len(db) - len(da))
    return int("".join(str(abs(x - y)) for x, y in zip(da, db))[::-1])


def _v6_when(s, step):
    return step == "subtract_numerators" and s.n1 >= s.n2


def _v6_apply(s, step):
    d = s.d2 if s.n1 == 0 else s.d1
    return replace(s, rn=column_difference_without_borrow(s.n1, s.n2), rd=d)


# V7: oduzimanje brojilaca

def _v7_when(s, step):
    return step == "subtract_numerators"


def _v7_apply(s, step):
    d = s.d2 if s.n1 == 0 else s.d1
    return replace(s, rn=s.n1 + s.n2, rd=d)


# V8: svođenje rezultata na najprostiji oblik

def _v8_when(s, step):
    return step in ("reduce_result", "reduce_number")


def _v8_leave_apply(s, step):
    return s


def _v8_numerator_only_when(s, step):
    x = s.result if step == "reduce_result" else Number(0, s.n1, s.d1)
    return _v8_when(s, step) and gcd(abs(x.n), x.d) > 1


def _v8_numerator_only_apply(s, step):
    x = s.result if step == "reduce_result" else Number(0, s.n1, s.d1)
    p = _smallest_prime_factor(gcd(abs(x.n), x.d))
    return replace(s, result=Number(x.w, x.n // p, x.d))


CATALOG = [
    Bug("V1_whole_over_denominator", "V1",
        "ceo broj upisuje u brojilac, bez množenja imeniocem",
        "2 − 1/3 → 2/3 − 1/3 = 1/3",
        "od celog broja se oduzima razlomak",
        _v1_when, _v1_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V2_ignore_whole", "V2",
        "zanemaruje cele delove i oduzima samo razlomke",
        "3 7/8 − 2 → 7/8",
        "bar jedan broj je mešoviti i celi delovi su različiti",
        _v2_ignore_whole_when, _v2_ignore_whole_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V2_ignore_fraction", "V2",
        "zanemaruje razlomačke delove i oduzima samo cele",
        "3 7/8 − 2 → 1",
        "bar jedan broj je mešoviti i razlomački delovi su različiti",
        _v2_ignore_fraction_when, _v2_ignore_fraction_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V3_skip_simplify", "V3",
        "preskače pojednostavljivanje pre oduzimanja",
        "6/8 − 1/4: u međukoraku ostaje 6/8; 3 1/2 − 2 3/2: ostaje 2 3/2",
        "prvi razlomak može da se skrati na imenilac drugog, ili mešoviti broj ima nepravi razlomljeni deo",
        _v3_when, _v3_skip_apply, f"{SOURCE_PDF}; {SOURCE_DECARLO}"),
    Bug("V3_numerator_only", "V3",
        "pri skraćivanju deli samo brojilac",
        "6/8 − 1/4 → 3/8 − 1/4 = 1/8",
        "prvi razlomak može da se skrati na imenilac drugog",
        _v3_numerator_only_when, _v3_numerator_only_apply, SOURCE_PDF),
    Bug("V4_subtract_denominators", "V4",
        "oduzima i imenioce",
        "3/4 − 1/8 → 2/(−4) = −1/2",
        "različiti imenioci u oduzimanju",
        _v4_subtract_denominators_when, _v4_subtract_denominators_apply,
        f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V4_larger_denominator", "V4",
        "uzima veći imenilac, a brojioce ne menja",
        "3/4 − 1/8 → 3/8 − 1/8 = 2/8",
        "različiti imenioci",
        _v4_when, _v4_larger_apply, f"{SOURCE_PDF}; {SOURCE_HOLISTIC}"),
    Bug("V4_denominator_without_numerator", "V4",
        "menja imenilac u zajednički, bez promene brojioca",
        "3/4 → 3/8",
        "različiti imenioci",
        _v4_when, _v4_without_numerator_apply, f"{SOURCE_PDF}; {SOURCE_HOLISTIC}"),
    Bug("V5_no_whole_decrement", "V5",
        "pozajmi celinu, ali ne umanji ceo deo",
        "3 2/5 − 4/5 → 3 3/5",
        "razlomački deo umanjenog je manji od razlomačkog dela umanjioca",
        _v5_when, _v5_no_decrement_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V5_add_ten", "V5",
        "pri pozajmljivanju dodaje 10 umesto imenioca",
        "3 2/5 − 4/5 → 2 12/5 − 4/5 = 2 8/5",
        "potrebno pozajmljivanje i imenilac nije 10",
        _v5_add_ten_when, _v5_add_ten_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V5_smaller_from_larger", "V5",
        "umesto pozajmljivanja oduzima manji brojilac od većeg",
        "3 2/5 − 4/5 → 3 2/5",
        "potrebno pozajmljivanje u oduzimanju",
        _v5_swap_when, _v5_swap_apply, f"{SOURCE_PDF}; {SOURCE_BROWN}"),
    Bug("V6_no_column_borrow", "V6",
        "ne pozajmljuje između cifara, u svakoj koloni oduzima manju cifru od veće",
        "32/37 − 17/37 → 25/37",
        "pri oduzimanju brojilaca potrebna je pozajmica između cifara",
        _v6_when, _v6_apply, f"{SOURCE_PDF}; {SOURCE_BROWN}; {SOURCE_SUBTRACTION}"),
    Bug("V7_add_instead", "V7",
        "sabira brojioce umesto da ih oduzima",
        "6/7 − 4/7 → 10/7",
        "oduzimanje brojilaca",
        _v7_when, _v7_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V8_leave_unreduced", "V8",
        "ostavlja rezultat neskraćen",
        "5/8 − 1/8 → 4/8",
        "rezultat nije u najprostijem obliku",
        _v8_when, _v8_leave_apply, f"{SOURCE_PDF}; {SOURCE_TATSUOKA}"),
    Bug("V8_reduce_numerator_only", "V8",
        "skraćuje samo brojilac",
        "4/8 → 2/8",
        "rezultat je skrativ",
        _v8_numerator_only_when, _v8_numerator_only_apply, SOURCE_PDF),
]

FALLBACK = Bug("fallback_skip", "*",
               "preskače korak za koji nema veštinu",
               "korak se ne izvršava, račun ide dalje",
               "nijedna greška veštine nije primenljiva na zadatak",
               lambda s, step: True, lambda s, step: s, SOURCE_FALLBACK)

BUGS = {bug.id: bug for bug in CATALOG}
BUGS_BY_SKILL = {}
for _bug in CATALOG:
    BUGS_BY_SKILL.setdefault(_bug.skill, []).append(_bug)


def catalog_records():
    """Katalog kao lista rečnika (za bugs.json i prikaz)."""
    return [
        {"id": b.id, "skill": b.skill, "description": b.description, "example": b.example,
         "condition": b.condition, "source": b.source, "weight": b.weight}
        for b in CATALOG + [FALLBACK]
    ]
