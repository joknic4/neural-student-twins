"""Provera 4: correct = 1 akko je Q-red zadatka podskup stanja (sva stanja, sve kombinacije grešaka)."""
from twins.checks import conjunctive_violations


def test_conjunctive_rule_families(family_tasks):
    tasks = [t for ts in family_tasks.values() for t in ts]
    assert conjunctive_violations(tasks) == []


def test_conjunctive_rule_diagnostic(diagnostic_tasks):
    assert conjunctive_violations(diagnostic_tasks) == []


def test_conjunctive_rule_frcsub(frcsub_tasks):
    assert conjunctive_violations(frcsub_tasks) == []
