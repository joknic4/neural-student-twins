"""Zapis brojeva kao (w, n, d) i ocena odgovora.

Broj je trojka celih brojeva: ceo deo w, brojilac n, imenilac d > 0.
Kod negativnog broja w i n imaju isti znak: -1 3/5 je (-1, -3, 5).
Fraction se koristi samo za proveru vrednosti, nikad za čuvanje odgovora,
jer "4/8" i "1/2" moraju da ostanu različiti odgovori.
"""
import re
from fractions import Fraction
from math import gcd
from typing import NamedTuple


class Number(NamedTuple):
    w: int
    n: int
    d: int


ZERO = Number(0, 0, 1)

_PATTERN = re.compile(r"^\s*(-)?\s*(?:(\d+)\s+(\d+)/(\d+)|(\d+)/(\d+)|(\d+))\s*$")


def make(w, n, d):
    """Pravi ispravan zapis od međurezultata računa.

    Imenilac postaje pozitivan, brojilac 0 briše razlomački deo, a ceo i
    razlomački deo suprotnog znaka spajaju se u jedan broj sa istim
    imeniocem (bez skraćivanja).
    """
    if d == 0:
        raise ValueError("imenilac ne sme biti 0")
    if d < 0:
        n, d = -n, -d
    if n == 0:
        return Number(w, 0, 1)
    if w != 0 and (w > 0) != (n > 0):
        total = w * d + n
        sign = -1 if total < 0 else 1
        whole, rest = divmod(abs(total), d)
        if rest == 0:
            return Number(sign * whole, 0, 1)
        return Number(sign * whole, sign * rest, d)
    return Number(w, n, d)


def to_text(x):
    w, n, d = x
    if w == 0 and n == 0:
        return "0"
    sign = "-" if (w < 0 or n < 0) else ""
    w, n = abs(w), abs(n)
    if n == 0:
        return f"{sign}{w}"
    if w == 0:
        return f"{sign}{n}/{d}"
    return f"{sign}{w} {n}/{d}"


def parse(text):
    match = _PATTERN.match(text)
    if not match:
        raise ValueError(f"neispravan zapis broja: {text!r}")
    minus, mw, mn, md, fn, fd, whole = match.groups()
    if whole is not None:
        w, n, d = int(whole), 0, 1
    elif fn is not None:
        w, n, d = 0, int(fn), int(fd)
    else:
        w, n, d = int(mw), int(mn), int(md)
    if d == 0:
        raise ValueError(f"imenilac je 0: {text!r}")
    if minus:
        w, n = -w, -n
    return Number(w, n, d)


def value(x):
    """Vrednost broja, samo za proveru."""
    w, n, d = x
    return w + Fraction(n, d)


def canonical(v):
    """Traženi oblik tačnog odgovora: skraćen mešoviti broj."""
    v = Fraction(v)
    sign = -1 if v < 0 else 1
    whole, rest = divmod(abs(v.numerator), v.denominator)
    if rest == 0:
        return Number(sign * whole, 0, 1)
    return Number(sign * whole, sign * rest, v.denominator)


def is_reduced_form(x):
    """Razlomak skraćen do kraja; kod mešovitog broja razlomački deo je pravi."""
    w, n, d = x
    if n == 0:
        return d == 1
    if d == 1:
        return False
    if gcd(abs(n), d) != 1:
        return False
    return w == 0 or abs(n) < d


def grade(answer, correct, intermediate=None, correct_intermediate=None, exact=False):
    """Ocena odgovora.

    value_ok: ista vrednost; form_ok: traženi oblik (skraćeno do kraja, ili
    tačno zadati zapis kad je exact=True); correct: sve tražene provere, uz
    međukorak kad zadatak traži V3.
    """
    value_ok = value(answer) == value(correct)
    form_ok = tuple(answer) == tuple(correct) if exact else is_reduced_form(answer)
    ok = value_ok and form_ok
    intermediate_ok = None
    if correct_intermediate is not None:
        intermediate_ok = intermediate is not None and tuple(intermediate) == tuple(correct_intermediate)
        ok = ok and intermediate_ok
    return {"value_ok": value_ok, "form_ok": form_ok,
            "intermediate_ok": intermediate_ok, "correct": int(ok)}
