"""IITA (minimized corrected, Sargin i Uenlue 2009), isti algoritam kao u notebooku 03."""
import networkx as nx
import numpy as np


def counterexamples(profiles):
    """b[i, j]: broj redova koji imaju j, a nemaju i (kontraprimeri za i -> j)."""
    profiles = np.asarray(profiles)
    m = profiles.shape[1]
    return np.array([[((profiles[:, i] == 0) & (profiles[:, j] == 1)).sum()
                      for j in range(m)] for i in range(m)])


def iita(b, p, n):
    """Vraća (diff, skup implikacija (i, j), procenjena greška).

    b[i, j]: broj kontraprimera za "i je preduslov za j"; p[i]: udeo sa i.
    """
    m = len(p)
    pairs = [(i, j) for i in range(m) for j in range(m) if i != j]
    selection, rel = [], set()
    for level in sorted({round(b[i, j], 6) for i, j in pairs}):
        new = {(i, j) for i, j in pairs if b[i, j] <= level + 1e-9} - rel
        changed = True
        while changed:
            changed = False
            cur = rel | new
            for i, j in list(new):
                if any(((h, i) in cur and (h, j) not in cur and h != j) or
                       ((j, h) in cur and (i, h) not in cur and h != i) for h in range(m)):
                    new.discard((i, j))
                    changed = True
        rel = rel | new
        if not selection or rel != selection[-1]:
            selection.append(set(rel))
    best = None
    for rel in selection:
        x1 = x2 = x3 = x4 = 0.0
        for i, j in pairs:
            if (i, j) in rel:
                x2 += -2 * b[i, j] * p[j] * n
                x4 += 2 * p[j] ** 2 * n ** 2
            elif (j, i) in rel:
                x1 += -2 * b[i, j] * p[i] * n + 2 * p[i] * p[j] * n ** 2 - 2 * p[i] ** 2 * n ** 2
                x3 += 2 * p[i] ** 2 * n ** 2
        gamma = -(x1 + x2) / (x3 + x4) if x3 + x4 > 0 else 0.0
        diff = 0.0
        for i, j in pairs:
            if (i, j) in rel:
                t = gamma * p[j] * n
            elif (j, i) in rel:
                t = (p[j] - p[i] + p[i] * gamma) * n
            else:
                t = (1 - p[i]) * p[j] * n
            diff += (b[i, j] - t) ** 2
        diff /= m * (m - 1)
        if best is None or diff < best[0]:
            best = (diff, rel, gamma)
    return best


def run_iita(matrix):
    """IITA nad binarnom matricom odgovora (redovi = učenici, kolone = zadaci)."""
    matrix = np.asarray(matrix)
    return iita(counterexamples(matrix), matrix.mean(0), len(matrix))


def item_hasse(implications, labels):
    """Haseov dijagram nad klasama ekvivalentnih zadataka.

    labels[i] je oznaka grupe zadatka i (npr. veština koju meri); klasa
    ekvivalencije dobija oznaku ako su joj svi članovi iz iste grupe.
    Vraća (skup ivica (a, b), lista klasa sa članovima).
    """
    graph = nx.DiGraph(list(implications))
    graph.add_nodes_from(range(len(labels)))
    condensed = nx.condensation(graph)
    reduced = nx.transitive_reduction(condensed)
    names, classes = {}, []
    for c in condensed:
        members = sorted(condensed.nodes[c]["members"])
        groups = sorted({labels[i] for i in members})
        names[c] = "=".join(groups)
        classes.append((names[c], members))
    edges = {(names[u], names[v]) for u, v in reduced.edges}
    return edges, classes
