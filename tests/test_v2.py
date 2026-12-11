"""Testovi za opcije iz configa koje koristi frcsub_v2 (v1 mora da ostane isti)."""
import json

import numpy as np
import pytest
import yaml

from twins.checks import conjunctive_violations
from twins.families import (DG_FAMILIES, FAMILIES, families_for, generate_family, make_task,
                            within_limits)
from twins.generate import _number_ladder, load_dataset
from twins.nn.serialize import format_step, serialize, trace_segments
from twins.student import assign_tasks, students_per_state

from conftest import ROOT

V2_CONFIG = ROOT / "configs" / "frcsub_v2.yaml"
V2_DATASET = ROOT / "datasets" / "frcsub_v2"
LIMITS = {"max_common_denominator": 24, "max_convert_product": 24}


@pytest.fixture(scope="module")
def config_v2():
    return yaml.safe_load(V2_CONFIG.read_text(encoding="utf-8"))


def test_default_families_are_v1(config):
    assert families_for(config) == FAMILIES and len(FAMILIES) == 18


def test_v2_families(config_v2):
    ids = [f.id for f in families_for(config_v2)]
    assert len(ids) == 22 and ids[-4:] == ["DG1", "DG2", "DG3", "DG4"]


def test_dg_families_give_valid_tasks(config_v2, diagnostic_tasks):
    exclude = {t.text for t in diagnostic_tasks}
    rng = np.random.default_rng(11)
    for family in DG_FAMILIES:
        tasks = generate_family(family, rng, _number_ladder(config_v2, family)[0], 6, exclude,
                                limits=LIMITS)
        assert len(tasks) == 6, family.id
        for task in tasks:
            assert set(task.q) == family.target
            assert task.text not in exclude
        assert conjunctive_violations(tasks) == []


def test_within_limits():
    assert within_limits(make_task("x", "subtract", (0, 3, 4), (0, 1, 6)), LIMITS)        # NZS 12
    assert not within_limits(make_task("x", "subtract", (0, 6, 7), (0, 1, 9)), LIMITS)    # NZS 63
    assert within_limits(make_task("x", "subtract", (0, 45, 61), (0, 28, 61)), LIMITS)    # isti imenilac
    assert not within_limits(make_task("x", "expand", (0, 2, 7), (0, 1, 5)), LIMITS)      # NZS 35
    assert within_limits(make_task("x", "convert", (3, 0, 1), (0, 0, 8)), LIMITS)         # 3 · 8 = 24
    assert not within_limits(make_task("x", "convert", (5, 0, 1), (0, 0, 17)), LIMITS)    # 5 · 17 = 85
    assert within_limits(make_task("x", "subtract", (0, 6, 7), (0, 1, 9)), None)


def test_students_per_state(config, config_v2):
    assert set(students_per_state(config).values()) == {200}
    counts = students_per_state(config_v2)
    assert counts["s12345678"] == 400 and counts["s12578"] == 300 and counts["s0"] == 200
    assert sum(counts.values()) == 6800


def test_assign_tasks_hard_families():
    pools = {f"F{k:02d}": list(range(10)) for k in range(1, 7)}
    picked = assign_tasks(pools, 14, np.random.default_rng(0), hard_families=["F03", "F05"])
    assert len(picked) == 14
    # Bez teških familija isti poziv daje isto kao ranije (isti tok slučajnih brojeva).
    a = assign_tasks(pools, 14, np.random.default_rng(0))
    b = assign_tasks(pools, 14, np.random.default_rng(0), hard_families=None)
    assert a == b


def test_serialization_detail_default_unchanged():
    task = make_task("x", "subtract", (4, 3, 6), (3, 5, 6))
    trace = [{"step": "separate_wholes", "result": "(4 − 3) + (3/6 − 5/6)"},
             {"step": "reduce_result", "result": "1 4/6"}]
    assert format_step(trace[0], task) == "(4-3)+(3/6-5/6)"
    assert trace_segments(trace, "1 4/6", task) == trace_segments(trace, "1 4/6")
    text, appended = serialize([0, 1, 0, 0, 0, 0, 1, 0], task, trace, "1 4/6")
    assert text.endswith("(4-3)+(3/6-5/6) ; 1 4/6 <EOS>") and not appended


@pytest.fixture(scope="module")
def dataset_v2():
    if not (V2_DATASET / "tasks.parquet").exists():
        pytest.skip("frcsub_v2 još nije generisan")
    return load_dataset(V2_DATASET)


def test_v2_dataset_limits_and_overlap(dataset_v2, config_v2):
    from twins.generate import tasks_from_frame
    tasks_df, _, _ = dataset_v2
    tasks = tasks_from_frame(tasks_df)
    generated = [t for t in tasks if t.split in ("train", "test")]
    fixed = {t.text for t in tasks if t.split in ("diagnostic", "frcsub")}
    assert all(within_limits(t, config_v2["limits"]) for t in generated)
    assert not {t.text for t in generated} & fixed
    assert len(tasks_df[tasks_df["split"] == "diagnostic"]) == 32


def test_v2_dataset_sizes_and_metadata(dataset_v2, config_v2):
    tasks_df, students_df, _ = dataset_v2
    metadata = json.loads((V2_DATASET / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["students_per_state"] == students_per_state(config_v2)
    assert students_df["state_id"].value_counts().to_dict() == metadata["students_per_state"]
    counts = tasks_df.groupby(["family", "split"]).size().unstack(fill_value=0)
    for family in families_for(config_v2):
        minimum = config_v2.get("family_min", {}).get(family.id, {})
        assert counts.loc[family.id, "train"] >= minimum.get("train", config_v2["min_train_per_family"])
        assert counts.loc[family.id, "test"] >= minimum.get("test", config_v2["min_test_per_family"])
