"""Familije zadataka FS01–FS15 i DP1–DP3, zapis (provera 3) i FrcSub 20 (provera 6)."""
import pandas as pd

from twins.checks import FRCSUB_NOTES, frcsub_comparison
from twins.families import (DP_FAMILIES, FAMILIES, FAMILY_BY_ID, FS_FAMILIES, generate_frcsub,
                            make_task)
from twins.fraction import parse, to_text, value
from twins.skills import SKILLS, STATE_SKILLS
from twins.solver import grade_solution, solve

from conftest import ROOT


def test_eighteen_families():
    assert [f.id for f in FS_FAMILIES] == [f"FS{k:02d}" for k in range(1, 16)]
    assert [f.id for f in DP_FAMILIES] == ["DP1", "DP2", "DP3"]


def test_every_family_generates_tasks(family_tasks):
    for family in FAMILIES:
        assert len(family_tasks[family.id]) == 8, family.id


def test_q_rows_equal_family_target(family_tasks):
    for family in FAMILIES:
        for task in family_tasks[family.id]:
            assert set(task.q) == family.target, (family.id, task.text)


def test_family_rules(family_tasks, frcsub_tasks):
    originals = {t.text for t in frcsub_tasks}
    for tasks in family_tasks.values():
        texts = [t.text for t in tasks]
        assert len(texts) == len(set(texts))
        assert not set(texts) & originals
        for task in tasks:
            if task.kind == "subtract":
                assert value(task.correct) >= 0


def test_fs_q_frcsub_matches_qmatrix():
    """Q-redovi FS familija iz plana poklapaju se sa data/frcsub_qmatrix.csv."""
    qmatrix = pd.read_csv(ROOT / "data" / "frcsub_qmatrix.csv")
    for family in FS_FAMILIES:
        for z in family.sources:
            row = qmatrix.iloc[int(z[1:]) - 1]
            original = {f"V{k + 1}" for k, x in enumerate(row) if x}
            assert original == family.q_frcsub, (family.id, z)


def test_fs15_target_comes_from_solver():
    family = FAMILY_BY_ID["FS15"]
    assert family.target == {"V1", "V2", "V3", "V7"}
    assert family.q_frcsub == {"V1", "V2", "V3", "V5", "V7"}


def test_reducible_result_gets_v8_automatically():
    task = make_task("FS05", "subtract", (0, 5, 8), (0, 1, 8))
    assert task.q == {"V7", "V8"} and not FAMILY_BY_ID["FS05"].accepts(task)


def test_dp1_answer_is_not_reduced():
    task = make_task("DP1", "convert", (3, 0, 1), (0, 0, 4))
    assert task.q == {"V1"} and to_text(task.correct) == "12/4"


def test_dp3_requires_intermediate():
    task = make_task("DP3", "subtract", (0, 6, 9), (0, 1, 3))
    assert task.q == {"V3", "V7"}
    assert to_text(task.correct_intermediate) == "2/3"


def test_v3_simplifies_improper_part_of_subtrahend():
    task = make_task("FS03", "subtract", (3, 1, 5), (1, 7, 5))
    assert task.q == {"V2", "V3", "V5", "V7"}
    assert to_text(task.correct_intermediate) == "2 2/5"
    # Bez V3 učenik pozajmljivanjem dobije tačan rezultat, ali međukorak nije sređen.
    without_v3 = solve(task, STATE_SKILLS["s125678"], {"V3": "V3_skip_simplify"})
    assert value(without_v3.answer) == value(task.correct)
    assert to_text(without_v3.intermediate) == "1 7/5"
    assert grade_solution(task, without_v3)["correct"] == 0


def test_text_roundtrip_for_all_numbers(family_tasks, diagnostic_tasks, frcsub_tasks):
    tasks = [t for ts in family_tasks.values() for t in ts] + diagnostic_tasks + frcsub_tasks
    for task in tasks:
        # Kod zadatka "convert" drugi zapis nosi samo traženi imenilac, nije broj.
        b = None if task.kind == "convert" else task.b
        for x in (task.a, b, task.correct, task.correct_intermediate):
            if x is not None:
                assert parse(to_text(x)) == x


def test_frcsub_q_rows_against_original():
    tasks = generate_frcsub(ROOT / "data" / "items_and_skills.md")
    table = frcsub_comparison(tasks, pd.read_csv(ROOT / "data" / "frcsub_qmatrix.csv"))
    assert len(table) == 20
    different = table[~table["poklapa se"]]
    # Svaka razlika mora da ima objašnjenje.
    assert (different["objašnjenje"] != "").all()
    assert set(different["zadatak"]) == {item for item, _ in FRCSUB_NOTES}
    assert set(SKILLS) >= set(",".join(table["automatski"]).replace(" ", "").split(","))
