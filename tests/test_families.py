"""Familije zadataka, zapis (provera 3) i FrcSub 20 (provera 6)."""
import pandas as pd

from twins.checks import FRCSUB_NOTES, frcsub_comparison
from twins.families import FAMILIES, FAMILY_BY_ID, make_task
from twins.fraction import parse, to_text, value
from twins.skills import SKILLS

from conftest import ROOT


def test_every_family_generates_tasks(family_tasks):
    for family in FAMILIES:
        assert len(family_tasks[family.id]) == 8, family.id


def test_q_rows_match_family_targets(family_tasks):
    for family in FAMILIES:
        for task in family_tasks[family.id]:
            assert task.q <= family.target
            assert family.target - family.optional <= task.q


def test_family_rules(family_tasks):
    for tasks in family_tasks.values():
        texts = [t.text for t in tasks]
        assert len(texts) == len(set(texts))
        for task in tasks:
            assert value(task.correct) > 0
            for x in (task.a, task.b):
                assert x.n < x.d or x.n == 0


def test_family_examples_from_plan():
    for family in FAMILIES:
        left, right = family.example.split(" − ")
        task = make_task(family.id, "subtract", parse(left), parse(right))
        assert family.target - family.optional <= task.q <= family.target, family.id


def test_f1_reducible_result_gets_v8_automatically():
    task = make_task("F1", "subtract", (0, 5, 8), (0, 1, 8))
    assert task.q == {"V7", "V8"} and not FAMILY_BY_ID["F1"].accepts(task)


def test_v3_task_requires_intermediate():
    task = make_task("F9", "subtract", (0, 6, 8), (0, 1, 4))
    assert to_text(task.correct_intermediate) == "3/4"


def test_text_roundtrip_for_all_numbers(family_tasks, diagnostic_tasks, frcsub_tasks):
    tasks = [t for ts in family_tasks.values() for t in ts] + diagnostic_tasks + frcsub_tasks
    for task in tasks:
        # Kod zadatka "convert" drugi zapis nosi samo traženi imenilac, nije broj.
        b = None if task.kind == "convert" else task.b
        for x in (task.a, b, task.correct, task.correct_intermediate):
            if x is not None:
                assert parse(to_text(x)) == x


def test_frcsub_q_rows_against_original():
    from twins.families import generate_frcsub
    tasks = generate_frcsub(ROOT / "data" / "items_and_skills.md")
    table = frcsub_comparison(tasks, pd.read_csv(ROOT / "data" / "frcsub_qmatrix.csv"))
    assert len(table) == 20
    different = table[~table["poklapa se"]]
    # Svaka razlika mora da ima objašnjenje.
    assert (different["objašnjenje"] != "").all()
    assert set(different["zadatak"]) == {item for item, _ in FRCSUB_NOTES}
    assert set(SKILLS) >= set(",".join(table["automatski"]).replace(" ", "").split(","))
