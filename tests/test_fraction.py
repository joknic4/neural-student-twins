"""Zapis brojeva i ocena odgovora."""
from fractions import Fraction

import pytest

from twins.fraction import Number, canonical, grade, make, parse, to_text, value


@pytest.mark.parametrize("x, text", [
    (Number(4, 1, 4), "4 1/4"),
    (Number(0, 3, 5), "3/5"),
    (Number(2, 0, 1), "2"),
    (Number(0, -2, 4), "-2/4"),
    (Number(-1, -3, 5), "-1 3/5"),
    (Number(0, 0, 1), "0"),
    (Number(0, 6, 3), "6/3"),
    (Number(2, 7, 5), "2 7/5"),
])
def test_text_roundtrip(x, text):
    assert to_text(x) == text
    assert parse(text) == x
    assert parse(to_text(x)) == x


def test_value_and_canonical():
    assert value(Number(4, 1, 4)) == Fraction(17, 4)
    assert canonical(Fraction(3, 2)) == Number(1, 1, 2)
    assert canonical(Fraction(-1, 2)) == Number(0, -1, 2)
    assert canonical(Fraction(2)) == Number(2, 0, 1)
    assert canonical(Fraction(0)) == Number(0, 0, 1)


def test_make_merges_mixed_signs():
    assert make(-2, 2, 5) == Number(-1, -3, 5)
    assert make(1, -2, 4) == Number(0, 2, 4)
    assert make(0, 2, -4) == Number(0, -2, 4)
    assert make(3, 0, 7) == Number(3, 0, 1)


@pytest.mark.parametrize("text, ok", [
    ("1 1/2", True), ("3/2", True), ("6/4", False), ("1 2/4", False),
    ("1 3/6", False), ("4/2", False),
])
def test_accepted_forms_for_three_halves(text, ok):
    correct = canonical(Fraction(3, 2))
    if text == "4/2":
        result = grade(parse(text), canonical(Fraction(2)))
    else:
        result = grade(parse(text), correct)
        assert result["value_ok"]
    assert result["correct"] == int(ok)


def test_unreduced_value_ok_form_not():
    result = grade(parse("4/8"), parse("1/2"))
    assert result == {"value_ok": True, "form_ok": False, "intermediate_ok": None, "correct": 0}


def test_whole_and_negative_forms():
    assert grade(parse("2"), parse("2"))["correct"] == 1
    assert grade(parse("-1/2"), parse("-1/2"))["correct"] == 1
    assert grade(parse("1 4/3"), parse("2 1/3"))["form_ok"] is False


def test_intermediate_required():
    ok = grade(parse("1/2"), parse("1/2"), parse("3/4"), parse("3/4"))
    bad = grade(parse("1/2"), parse("1/2"), parse("6/8"), parse("3/4"))
    assert ok["correct"] == 1 and bad["correct"] == 0 and bad["value_ok"]


def test_exact_form():
    assert grade(parse("6/3"), parse("6/3"), exact=True)["correct"] == 1
    assert grade(parse("2"), parse("6/3"), exact=True)["correct"] == 0
