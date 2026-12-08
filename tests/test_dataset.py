"""Provere nad gotovim datasetom (provere 3, 4, 5, 7 i 8) i reproduktivnost."""
import json

import pandas as pd
import pytest
import yaml

from twins.checks import (check_roundtrip, dataset_conjunctive, dataset_diagnostic, noise_off,
                          oracle_iita)
from twins.generate import build_dataset, load_dataset
from twins.skills import SKILLS

from conftest import ROOT

DATASET = ROOT / "datasets" / "frcsub_v1"

TASK_COLUMNS = ["task_id", "family", "kind", "split", "w1", "n1", "d1", "w2", "n2", "d2", "text",
                "correct", "correct_intermediate", *[f"q_{v}" for v in SKILLS], "diag_skill",
                "frcsub_item"]
STUDENT_COLUMNS = ["student_id", "state_id", *SKILLS, "bug_choice", "consistency", "slip", "omit"]
RESPONSE_COLUMNS = ["student_id", "task_id", "answer", "answer_clean", "intermediate", "trace",
                    "bugs", "slipped", "omitted", "value_ok", "form_ok", "correct"]


@pytest.fixture(scope="module")
def dataset():
    if not (DATASET / "tasks.parquet").exists():
        pytest.skip("dataset još nije generisan (notebook 05)")
    return load_dataset(DATASET)


def test_schema(dataset):
    tasks, students, responses = dataset
    assert set(TASK_COLUMNS) <= set(tasks.columns)
    assert set(STUDENT_COLUMNS) <= set(students.columns)
    assert set(RESPONSE_COLUMNS) <= set(responses.columns)
    assert tasks["task_id"].is_unique
    # F zadaci se ne ponavljaju i ne poklapaju se sa D i FrcSub zadacima
    # (D2_01 i D7_01 su namerno isti kao FrcSub Z9 i Z6).
    generated = tasks[tasks["split"].isin(["train", "test"])]["text"]
    fixed = set(tasks[tasks["split"].isin(["diagnostic", "frcsub"])]["text"])
    assert generated.is_unique and not set(generated) & fixed
    assert students["student_id"].is_unique


def test_sizes_and_splits(dataset, config):
    tasks, students, responses = dataset
    assert len(students) == 26 * config["students_per_state"]
    assert students["state_id"].value_counts().eq(config["students_per_state"]).all()
    assert set(tasks["split"]) == {"train", "test", "diagnostic", "frcsub"}
    assert (tasks["split"] == "diagnostic").sum() == 32
    assert (tasks["split"] == "frcsub").sum() == 20
    split_of = tasks.set_index("task_id")["split"]
    assert (responses["task_id"].map(split_of) == responses["split"]).all()
    per_student = responses.groupby(["student_id", "split"]).size().unstack()
    assert (per_student["train"] == config["tasks_per_student"]).all()
    assert (per_student["test"] == config["test_tasks_per_student"]).all()
    assert (per_student["diagnostic"] == 32).all() and (per_student["frcsub"] == 20).all()
    assert not responses.duplicated(["student_id", "task_id"]).any()


def test_train_covers_all_families(dataset):
    tasks, _, responses = dataset
    family = tasks.set_index("task_id")["family"]
    train = responses[responses["split"] == "train"]
    counts = train.assign(family=train["task_id"].map(family)).groupby(["student_id", "family"]).size()
    assert counts.unstack().shape[1] == 18
    assert counts.between(2, 3).all()


def test_roundtrip(dataset):
    tasks, _, responses = dataset
    assert check_roundtrip(tasks, responses) == 0


def test_conjunctive_rule_on_dataset(dataset):
    tasks, students, responses = dataset
    assert dataset_conjunctive(tasks, responses, students) == 0


def test_diagnostic_rule_on_dataset(dataset):
    tasks, students, responses = dataset
    assert dataset_diagnostic(tasks, responses, students) == 0


def test_oracle_iita(dataset):
    tasks, _, responses = dataset
    edges, _, expected = oracle_iita(responses, tasks)
    assert edges == expected and len(edges) == 10


def test_noise_off(dataset):
    assert noise_off(dataset[2])
    assert not dataset[2]["slipped"].any() and not dataset[2]["omitted"].any()


def test_description_files(dataset):
    for name in ("states.json", "bugs.json", "families.json", "metadata.json"):
        json.loads((DATASET / name).read_text(encoding="utf-8"))
    assert len(pd.read_csv(DATASET / "sample.csv")) == 200


def test_same_config_gives_same_dataset(tmp_path, config):
    small = {**config, "students_per_state": 2, "tasks_per_family": 25}
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(small, allow_unicode=True), encoding="utf-8")
    first = load_dataset(build_dataset(path, ROOT, out_dir=tmp_path / "a"))
    second = load_dataset(build_dataset(path, ROOT, out_dir=tmp_path / "b"))
    for x, y in zip(first, second):
        pd.testing.assert_frame_equal(x, y)


def test_existing_dataset_is_not_overwritten(tmp_path, config):
    small = {**config, "students_per_state": 1, "tasks_per_family": 20}
    path = tmp_path / "small.yaml"
    path.write_text(yaml.safe_dump(small, allow_unicode=True), encoding="utf-8")
    build_dataset(path, ROOT, out_dir=tmp_path / "c")
    with pytest.raises(FileExistsError):
        build_dataset(path, ROOT, out_dir=tmp_path / "c")
