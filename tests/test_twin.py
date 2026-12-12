"""Testovi za korišćenje blizanca (twin.py i scripts/ask_twin.py)."""
import subprocess
import sys

import pytest

from twins.nn.twin import TwinInputError, check_state, parse_skills, parse_task, solve

from conftest import ROOT

MODEL = ROOT / "models" / "frcsub_v2_transformer"
ALL = {"V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"}


@pytest.fixture(scope="module")
def twin():
    if not (MODEL / "model.pt").exists():
        pytest.skip("model frcsub_v2_transformer ne postoji")
    from twins.nn.train import load_model
    return load_model(MODEL, device="cpu")


def test_parse_task_formats():
    expected = {
        "4 1/4 - 2 3/4": ("subtract", "1 1/2"),
        "4 1/4 − 2 3/4": ("subtract", "1 1/2"),
        "2 = ?/3": ("convert", "6/3"),
        "skrati 12/18": ("reduce", "2/3"),
        "prosiri 3/4 , 1/8": ("expand", "6/8"),
        "proširi 3/4 , 1/8": ("expand", "6/8"),
        "pozajmi 3 2/5": ("borrow", "2 7/5"),
    }
    from twins.fraction import to_text
    for text, (kind, correct) in expected.items():
        task = parse_task(text)
        assert task.kind == kind and to_text(task.correct) == correct, text


def test_invalid_input_messages():
    with pytest.raises(TwinInputError, match="Nepoznata veština: 9"):
        parse_skills((2, 9))
    for given in [(2, 7), [7, 2], {2, 7}, "2, 7", "(2, 7)", "V2,V7", {"V2", "V7"}]:
        assert parse_skills(given) == {"V2", "V7"}, given
    assert parse_skills(7) == {"V7"} and parse_skills(()) == frozenset()
    with pytest.raises(TwinInputError, match="ne može da se pročita"):
        parse_task("dva minus jedan")
    with pytest.raises(TwinInputError, match="negativan"):
        parse_task("1/7 - 6/7")
    with pytest.raises(TwinInputError, match="Najbliža dozvoljena stanja"):
        check_state(parse_skills({"V5"}))
    assert check_state(parse_skills("V2, V7")) == "s27"
    assert parse_skills("") == frozenset()


def test_full_state_solves_easy_task(twin):
    model, tokenizer = twin
    result = solve(model, tokenizer, ALL, "6/7 - 4/7", greedy=True)
    answer = result.answers[0]
    assert answer.answer == "2/7" and answer.correct == 1 and answer.possible


def test_sampling_gives_requested_count(twin):
    model, tokenizer = twin
    result = solve(model, tokenizer, {"V2", "V7"}, "4 1/4 - 2 3/4", n=3)
    assert len(result.answers) == 3
    assert all(a.correct == 0 for a in result.answers)        # bez V5 i V8 ne može tačno


def test_ask_twin_script_runs():
    if not (MODEL / "model.pt").exists():
        pytest.skip("model frcsub_v2_transformer ne postoji")
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "ask_twin.py"), "--skills", "2,7",
                          "--task", "4 1/4 - 2 3/4", "--n", "2", "--device", "cpu"],
                         capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    assert "Stanje s27" in run.stdout
    bad = subprocess.run([sys.executable, str(ROOT / "scripts" / "ask_twin.py"), "--skills", "5",
                          "--task", "6/7 - 4/7", "--device", "cpu"], capture_output=True, text=True,
                         cwd=ROOT)
    assert bad.returncode == 2 and "Neispravan unos" in bad.stdout
