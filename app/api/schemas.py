from typing import Literal

from pydantic import BaseModel


class Skill(BaseModel):
    id: str
    rank: int
    prerequisites: list[str]


class State(BaseModel):
    id: str
    skills: list[str]


class Transition(BaseModel):
    source: str
    target: str
    skill: str


class KnowledgeSpace(BaseModel):
    skills: list[Skill]
    states: list[State]
    transitions: list[Transition]


class SimulationRequest(BaseModel):
    state_id: str
    task: str


class Step(BaseModel):
    expression: str
    skill: str | None
    bug_id: str | None


class Answer(BaseModel):
    answer: str | None
    grade: Literal["correct", "not_reduced", "incorrect", "unreadable"]
    explained: bool
    steps: list[Step]


class Simulation(BaseModel):
    task: str
    kind: str
    state_id: str
    outside_training_range: bool
    answers: list[Answer]


class SolvingStatesRequest(BaseModel):
    task: str


class SolvingStates(BaseModel):
    task: str
    state_ids: list[str]
