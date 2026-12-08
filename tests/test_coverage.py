"""Provere 9–12: pokrivenost prelaza, razdvajanje stanja, veličina familija, FrcSub 20."""
import pytest

from twins.checks import (family_sizes, frcsub_membership, frcsub_membership_ok, state_separation,
                          transition_coverage)
from twins.families import FAMILIES, FS_FAMILIES
from twins.generate import load_dataset

from conftest import ROOT


def test_transition_coverage():
    assert transition_coverage(FS_FAMILIES)["pokriven"].sum() == 39
    table = transition_coverage(FAMILIES)
    assert len(table) == 47 and table["pokriven"].all()


def test_state_separation():
    assert state_separation(FS_FAMILIES)[0] == 18
    count, same = state_separation(FAMILIES)
    assert count == 26 and same == []


def test_frcsub_membership(frcsub_tasks):
    table = frcsub_membership(frcsub_tasks)
    assert len(table) == 20 and (table["broj familija"] == 1).all()
    assert frcsub_membership_ok(table)
    assert set(table.loc[~table["isti Q"], "zadatak"]) == {"Z4", "Z10", "Z11"}


def test_family_sizes_on_dataset(config):
    path = ROOT / "datasets" / "frcsub_v1"
    if not (path / "tasks.parquet").exists():
        pytest.skip("dataset još nije generisan (notebook 05)")
    tasks, _, _ = load_dataset(path)
    table = family_sizes(tasks, config["min_train_per_family"], config["min_test_per_family"])
    assert len(table) == 18 and table["prošlo"].all()
