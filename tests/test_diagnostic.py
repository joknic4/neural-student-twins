"""Provera 5: dijagnostički zadatak za veštinu v je tačan akko v pripada stanju."""
from twins.checks import diagnostic_violations
from twins.skills import SKILLS, prerequisite_closure


def test_diagnostic_structure(diagnostic_tasks):
    assert len(diagnostic_tasks) == 32
    for skill in SKILLS:
        tasks = [t for t in diagnostic_tasks if t.diag_skill == skill]
        assert len(tasks) == 4
        for task in tasks:
            assert skill in task.q
            assert task.q <= {skill} | prerequisite_closure(skill)


def test_diagnostic_fixed_examples(diagnostic_tasks):
    first = {t.diag_skill: t.text for t in diagnostic_tasks if t.task_id.endswith("_01")}
    assert first["V7"] == "6/7 − 4/7"
    assert first["V2"] == "3 7/8 − 2"
    assert first["V6"] == "32/37 − 17/37"
    assert first["V8"] == "Skrati 12/18"


def test_diagnostic_rule(diagnostic_tasks):
    assert diagnostic_violations(diagnostic_tasks) == []
