"""Web API over the twin model (app/api)."""
import sys

import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT))

MODEL = ROOT / "models" / "frcsub_v2_transformer" / "model.pt"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="model frcsub_v2_transformer is missing")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.api.main import app
    with TestClient(app) as client:
        yield client


def test_knowledge_space(client):
    space = client.get("/api/knowledge-space").json()
    assert len(space["skills"]) == 8
    assert len(space["states"]) == 26
    assert len(space["transitions"]) == 47
    assert {"source": "s0", "target": "s1", "skill": "V1"} in space["transitions"]


def test_simulation_shape(client):
    response = client.post("/api/simulations", json={"state_id": "s27", "task": "4 1/4 − 2 3/4"})
    assert response.status_code == 200
    body = response.json()
    assert body["task"] == "4 1/4 - 2 3/4" and body["kind"] == "subtract"
    assert body["outside_training_range"] is False
    assert len(body["answers"]) == 5
    for answer in body["answers"]:
        assert answer["grade"] in {"correct", "not_reduced", "incorrect", "unreadable"}
        assert answer["steps"]
        assert all(set(step) == {"expression", "skill", "bug_id"} for step in answer["steps"])


@pytest.mark.parametrize("task, code", [
    ("", "empty_task"),
    ("abc", "unreadable_task"),
    ("3/0 - 1/4", "zero_denominator"),
    ("2 = ?/0", "zero_denominator"),
    ("1/4 - 3/4", "negative_result"),
    ("skrati 3/2", "unsupported_task"),
    ("1/" + "9" * 70 + " - 1/" + "9" * 70, "task_too_long"),
])
def test_input_errors(client, task, code):
    response = client.post("/api/simulations", json={"state_id": "s27", "task": task})
    assert response.status_code == 422
    assert response.json()["detail"] == code


def test_unknown_state(client):
    response = client.post("/api/simulations", json={"state_id": "s5", "task": "6/7 - 4/7"})
    assert response.status_code == 404


def test_outside_training_range(client):
    body = client.post("/api/simulations", json={"state_id": "s12345678", "task": "7 1/30 - 2 29/30"}).json()
    assert body["outside_training_range"] is True


def test_solving_states(client):
    body = client.post("/api/solving-states", json={"task": "6/7  −  4/7"}).json()
    assert body["task"] == "6/7 - 4/7"
    assert "s12345678" in body["state_ids"] and "s0" not in body["state_ids"]


def test_matching_trace_is_explained():
    from app.api.twin_service import _answer, explained_traces, read_task
    from twins.skills import skills_of

    _, task = read_task("4 1/4 - 2 3/4")
    traces = explained_traces(task, skills_of("s27"))
    output = " (4-2)+(1/4-3/4) ; (4-2)+(3/4-1/4) ; (4-2)+2/4 ; 2 2/4 <EOS>"
    answer = _answer(task, output, traces.get(output))
    assert answer.explained
    assert [(step.skill, step.bug_id) for step in answer.steps] == [
        ("V2", None), ("V5", "V5_smaller_from_larger"), ("V7", None), ("V8", "V8_leave_unreduced"),
    ]
    assert answer.grade == "incorrect"


def test_unmatched_trace_gets_no_explanation():
    from app.api.twin_service import _answer, explained_traces, read_task
    from twins.skills import skills_of

    _, task = read_task("4 1/4 - 2 3/4")
    traces = explained_traces(task, skills_of("s27"))
    output = " (4-2)+(1/4-3/4) ; 9/4 ; 2 2/4 <EOS>"
    answer = _answer(task, output, traces.get(output))
    assert not answer.explained
    assert all(step.skill is None and step.bug_id is None for step in answer.steps)


def test_not_reduced_grade():
    from app.api.twin_service import _answer, read_task

    _, task = read_task("5/8 - 1/8")
    assert _answer(task, " 4/8 <EOS>", None).grade == "not_reduced"
    assert _answer(task, " 1/2 <EOS>", None).grade == "correct"
    assert _answer(task, " 4/ <EOS>", None).grade == "unreadable"
