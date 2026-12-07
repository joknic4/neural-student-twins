"""Stanja i prelazi moraju da se poklope sa notebookom 04."""
import networkx as nx

from twins import skills

NOTEBOOK_04_STATES = [
    "s0", "s1", "s2", "s7", "s12", "s17", "s27", "s67", "s127", "s167", "s267",
    "s1257", "s1267", "s1278", "s12378", "s12567", "s12578", "s12678", "s123578",
    "s123678", "s124678", "s125678", "s1234678", "s1235678", "s1245678", "s12345678",
]


def test_states_match_notebook_04():
    assert skills.STATE_IDS == NOTEBOOK_04_STATES
    assert len(skills.allowed_profiles()) == 45
    assert skills.STATE_GRAPH.number_of_edges() == 47
    assert nx.is_directed_acyclic_graph(skills.STATE_GRAPH)


def test_transitions_add_one_skill():
    for u, v, skill in skills.TRANSITIONS:
        assert skills.STATE_SKILLS[v] - skills.STATE_SKILLS[u] == {skill}
    assert set(skills.STATE_GRAPH.successors("s0")) == {"s1", "s2", "s7"}


def test_states_respect_prerequisites():
    for state in skills.STATE_SKILLS.values():
        assert skills.is_allowed(state)


def test_state_id_roundtrip():
    for name, state in skills.STATE_SKILLS.items():
        assert skills.state_id(state) == name
        assert skills.skills_of(name) == state


def test_target_hasse_edges():
    expected = {("V7", "V6"), ("V7", "V5"), ("V7", "V8"), ("V2", "V5"), ("V2", "V8"),
                ("V1", "V5"), ("V1", "V8"), ("V6", "V4"), ("V8", "V3"), ("V8", "V4")}
    assert skills.hasse_edges() == expected


def test_prerequisite_closure():
    assert skills.prerequisite_closure("V3") == {"V7", "V8", "V1"}
    assert skills.prerequisite_closure("V7") == set()
