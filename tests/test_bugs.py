"""Provera 2: svaki bug iz kataloga daje odgovor naveden u ekspertskom PDF-u."""
from twins.bugs import BUGS_BY_SKILL, CATALOG
from twins.checks import BUG_EXAMPLES, check_bug_examples
from twins.skills import SKILLS


def test_catalog_has_fifteen_rules_for_all_skills():
    assert len(CATALOG) == 15
    assert set(BUGS_BY_SKILL) == set(SKILLS)
    assert all(bug.source for bug in CATALOG)


def test_every_bug_has_an_example():
    assert {bug.id for bug in CATALOG} <= {row[0] for row in BUG_EXAMPLES}


def test_bug_examples():
    table = check_bug_examples()
    failed = table[~table["prošlo"]]
    assert failed.empty, failed.to_string()
