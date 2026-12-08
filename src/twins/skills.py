"""Veštine V1–V8, ekspertski preduslovi i 26 stanja znanja.

Logika je ista kao u notebooku 04: BFS od praznog stanja, sedam preduslova
i ograničenje razlike rangova d = 3. Lista stanja se ne zadaje ručno.
"""
from collections import deque
from itertools import combinations

import networkx as nx

SKILLS = ["V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"]

# Nazivi u kodu (engleski) i nazivi za prikaz (srpski).
SKILL_IDS = {
    "V1": "convert_whole",
    "V2": "separate_whole",
    "V3": "simplify_before",
    "V4": "common_denominator",
    "V5": "borrow_whole",
    "V6": "borrow_column",
    "V7": "subtract_numerators",
    "V8": "reduce_result",
}

SKILL_NAMES = {
    "V1": "Pretvaranje celog broja u razlomak",
    "V2": "Razdvajanje celog i razlomačkog dela",
    "V3": "Pojednostavljivanje pre oduzimanja",
    "V4": "Zajednički imenilac",
    "V5": "Pozajmljivanje iz celog dela",
    "V6": "Pozajmljivanje između cifara",
    "V7": "Oduzimanje brojilaca",
    "V8": "Svođenje rezultata na najprostiji oblik",
}

# Ekspertski redosled težine (od najlakše ka najtežoj), nije strogi preduslov.
DIFFICULTY_ORDER = ["V7", "V2", "V1", "V6", "V5", "V8", "V3", "V4"]
DIFFICULTY_RANK = {skill: rank for rank, skill in enumerate(DIFFICULTY_ORDER, 1)}

# Strelica (a, b): a je obavezan preduslov za b.
PREREQUISITES = [
    ("V7", "V6"), ("V1", "V5"), ("V2", "V5"), ("V1", "V8"),
    ("V7", "V3"), ("V8", "V3"), ("V8", "V4"),
]

MAX_RANK_GAP = 3


def state_id(skills):
    """Oznaka stanja kao u notebooku 04, npr. {V1, V2, V5, V7} -> 's1257'."""
    return "s" + ("".join(v[1:] for v in sorted(skills)) or "0")


def skills_of(state):
    """Obrnuto od state_id: 's1257' -> frozenset({'V1', 'V2', 'V5', 'V7'})."""
    digits = state[1:]
    return frozenset() if digits == "0" else frozenset(f"V{c}" for c in digits)


def is_allowed(skills):
    return all(a in skills or b not in skills for a, b in PREREQUISITES)


def allowed_profiles():
    """Svi profili (od 256) koji poštuju preduslove."""
    return {
        frozenset(group)
        for k in range(len(SKILLS) + 1)
        for group in combinations(SKILLS, k)
        if is_allowed(group)
    }


def next_skills(state, d=MAX_RANK_GAP):
    """Dozvoljene nove veštine prema preduslovima i razlici rangova."""
    missing = [v for v in DIFFICULTY_ORDER if v not in state]
    if not missing:
        return []
    min_rank = DIFFICULTY_RANK[missing[0]]
    return [v for v in missing
            if DIFFICULTY_RANK[v] - min_rank <= d and is_allowed(state | {v})]


def build_state_graph(d=MAX_RANK_GAP):
    """BFS od praznog stanja; svaki čvor i prelaz nastaju iz pravila."""
    start = frozenset()
    visited = {start}
    queue = deque([start])
    graph = nx.DiGraph()
    graph.add_node(state_id(start), skills=start)
    while queue:
        state = queue.popleft()
        for v in next_skills(state, d):
            target = state | {v}
            if target not in visited:
                visited.add(target)
                queue.append(target)
                graph.add_node(state_id(target), skills=target)
            graph.add_edge(state_id(state), state_id(target), skill=v)
    return graph


STATE_GRAPH = build_state_graph()
STATE_SKILLS = dict(STATE_GRAPH.nodes(data="skills"))
# Redosled stanja: po broju veština, pa po oznaci (isti kao u notebooku 04).
STATE_IDS = [
    name
    for k in range(len(SKILLS) + 1)
    for name in sorted(n for n, s in STATE_SKILLS.items() if len(s) == k)
]
TRANSITIONS = list(STATE_GRAPH.edges(data="skill"))


def prerequisite_closure(skill):
    """Svi (i posredni) preduslovi veštine."""
    graph = nx.DiGraph(PREREQUISITES)
    return set(nx.ancestors(graph, skill)) if skill in graph else set()


def implications(states=None):
    """Parovi (a, b) za koje u svakom stanju važi: ako ima b, ima i a."""
    states = list(STATE_SKILLS.values()) if states is None else states
    return {(a, b) for a in SKILLS for b in SKILLS
            if a != b and all(a in s or b not in s for s in states)}


def hasse_edges(states=None):
    """Haseov dijagram implikacija (tranzitivna redukcija)."""
    graph = nx.DiGraph(sorted(implications(states)))
    graph.add_nodes_from(SKILLS)
    return set(nx.transitive_reduction(graph).edges)


def format_skills(skills):
    return "{" + ", ".join(sorted(skills)) + "}" if skills else "∅"
