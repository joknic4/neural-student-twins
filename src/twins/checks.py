"""Provere 1–8 iz plana. Koriste ih i pytest testovi i notebook 05."""
import numpy as np
import pandas as pd

from .fraction import parse, to_text
from .iita import item_hasse, run_iita
from .skills import SKILLS, STATE_IDS, STATE_SKILLS, TRANSITIONS, hasse_edges, skills_of
from .solver import enumerate_outcomes, grade_solution, solve, solve_consistent
from .families import FAMILIES, FRCSUB_FAMILY, FS_FAMILIES, families_for, make_task, within_limits

ALL = set(SKILLS)

# Provera 1: zadatak iz ekspertskog PDF-a, učenici A–D (bugovi navedeni u PDF-u).
PDF_EXAMPLE = {
    "task": ((4, 1, 4), (2, 3, 4)),
    "students": [
        ("A", {"V7"}, {"V2": "V2_ignore_whole", "V8": "V8_leave_unreduced"}, "-2/4"),
        ("B", {"V2", "V7"}, {"V5": "V5_smaller_from_larger", "V8": "V8_leave_unreduced"}, "2 2/4"),
        ("C", {"V1", "V2", "V5", "V7"}, {"V8": "V8_leave_unreduced"}, "1 2/4"),
        ("D", {"V1", "V2", "V5", "V7", "V8"}, {}, "1 1/2"),
    ],
}

# Provera 2: svaki bug na svom primeru iz kataloga.
# (bug, vrsta, a, b, veštine koje fale, očekivan odgovor, očekivan međukorak)
BUG_EXAMPLES = [
    ("V1_whole_over_denominator", "subtract", (2, 0, 1), (0, 1, 3), {"V1"}, "1/3", None),
    ("V1_whole_over_denominator", "convert", (2, 0, 1), (0, 0, 3), {"V1"}, "2/3", None),
    ("V2_ignore_whole", "subtract", (3, 7, 8), (2, 0, 1), {"V2"}, "7/8", None),
    ("V2_ignore_fraction", "subtract", (3, 7, 8), (2, 0, 1), {"V2"}, "1", None),
    ("V3_skip_simplify", "subtract", (0, 6, 8), (0, 1, 4), {"V3"}, "1/2", "6/8"),
    ("V3_numerator_only", "subtract", (0, 6, 8), (0, 1, 4), {"V3"}, "1/8", "3/8"),
    ("V3_skip_simplify", "subtract", (3, 1, 2), (2, 3, 2), {"V3"}, "0", "2 3/2"),
    ("V4_subtract_denominators", "subtract", (0, 3, 4), (0, 1, 8), {"V4"}, "-1/2", None),
    ("V4_larger_denominator", "subtract", (0, 3, 4), (0, 1, 8), {"V4", "V8"}, "2/8", None),
    ("V4_denominator_without_numerator", "expand", (0, 3, 4), (0, 1, 8), {"V4"}, "3/8", None),
    ("V5_no_whole_decrement", "subtract", (3, 2, 5), (0, 4, 5), {"V5"}, "3 3/5", None),
    ("V5_add_ten", "borrow", (3, 2, 5), None, {"V5"}, "2 12/5", None),
    ("V5_smaller_from_larger", "subtract", (3, 2, 5), (0, 4, 5), {"V5"}, "3 2/5", None),
    ("V6_no_column_borrow", "subtract", (0, 32, 37), (0, 17, 37), {"V6"}, "25/37", None),
    ("V7_add_instead", "subtract", (0, 6, 7), (0, 4, 7), {"V7"}, "10/7", None),
    ("V8_leave_unreduced", "subtract", (0, 5, 8), (0, 1, 8), {"V8"}, "4/8", None),
    ("V8_reduce_numerator_only", "subtract", (0, 5, 8), (0, 1, 8), {"V8"}, "2/8", None),
]

# Provera 6: objašnjenja razlika automatskog Q-reda i originalne Q-matrice.
FRCSUB_NOTES = {
    ("Z4", "V5"): "Posle sređivanja umanjioca (2 3/2 → 3 1/2) razlika je 3 1/2 − 3 1/2, "
                  "pa pozajmljivanje nije potrebno.",
    ("Z10", "V6"): "Posle pozajmljivanja 16/12 − 7/12, a 16 − 7 traži pozajmicu između cifara. "
                   "Original V6 beleži samo u zadacima 1 i 18.",
    ("Z11", "V3"): "Umanjilac 2 4/3 ima nepravi razlomljeni deo, pa ga V3 sređuje u 3 1/3. "
                   "Original ovde ne beleži V3, iako ga beleži za isti oblik u Z4, Z19 i Z20.",
    ("Z11", "V5"): "Posle sređivanja razlika je 4 1/3 − 3 1/3, pa pozajmljivanje nije potrebno.",
    ("Z19", "V5"): "Ceo broj se piše kao 3 3/3 (V1), a umanjilac se sređuje u 2 1/3 (V3), "
                   "pa pozajmljivanje nije potrebno.",
}

# Provera 12: originali čiji automatski Q-red nije jednak Q-redu njihove familije.
FRCSUB_FAMILY_EXCEPTIONS = {
    "Z4": "sam original ne traži pozajmljivanje; familija FS03 uzima instance koje ga traže (kao Z20)",
    "Z10": "original traži i V6; instance familije FS08 su bez pozajmice između cifara",
    "Z11": "posle sređivanja umanjioca original traži V3, a ne V5; njegova struktura nije deo FS09",
}


def check_pdf_example():
    a, b = PDF_EXAMPLE["task"]
    task = make_task("F10", "subtract", a, b)
    rows = []
    for name, skills, choice, expected in PDF_EXAMPLE["students"]:
        got = to_text(solve(task, skills, choice).answer)
        rows.append({"učenik": name, "stanje": "{" + ", ".join(sorted(skills)) + "}",
                     "očekivano": expected, "dobijeno": got, "prošlo": got == expected})
    return pd.DataFrame(rows)


def check_bug_examples():
    rows = []
    for bug_id, kind, a, b, missing, expected, intermediate in BUG_EXAMPLES:
        task = make_task("check", kind, a, b)
        skill = bug_id.split("_")[0]
        solution = solve(task, ALL - missing, {skill: bug_id})
        got = to_text(solution.answer)
        got_mid = to_text(solution.intermediate) if solution.intermediate else None
        ok = got == expected and bug_id in solution.bugs and (intermediate is None or got_mid == intermediate)
        rows.append({"greška": bug_id, "zadatak": task.text, "očekivano": expected,
                     "dobijeno": got, "međukorak": got_mid or "", "prošlo": ok})
    return pd.DataFrame(rows)


def check_roundtrip(tasks_df, responses_df=None):
    """parse(to_text(x)) == x za sve brojeve u zadacima i sve odgovore. Vraća broj grešaka."""
    from .fraction import Number
    failures = 0
    for row in tasks_df.itertuples(index=False):
        numbers = [Number(int(row.w1), int(row.n1), int(row.d1))]
        if row.kind != "convert" and not pd.isna(row.d2):
            numbers.append(Number(int(row.w2), int(row.n2), int(row.d2)))
        failures += sum(parse(to_text(x)) != x for x in numbers)
        for text in (row.correct, row.correct_intermediate):
            if text is not None and not pd.isna(text):
                failures += to_text(parse(text)) != text
    if responses_df is not None:
        for col in ("answer", "answer_clean", "intermediate"):
            for text in responses_df[col].dropna().unique():
                failures += to_text(parse(text)) != text
    return int(failures)


def conjunctive_violations(tasks):
    """Broj (zadatak, stanje, kombinacija grešaka) gde correct != (Q ⊆ stanje)."""
    violations = []
    for task in tasks:
        for state_id in STATE_IDS:
            state = STATE_SKILLS[state_id]
            expected = int(task.q <= state)
            for choice, _ in enumerate_outcomes(task, state):
                solution = solve_consistent(task, state, choice)
                if grade_solution(task, solution)["correct"] != expected:
                    violations.append((task.task_id, state_id, choice))
    return violations


def diagnostic_violations(tasks):
    """Dijagnostički zadatak za v je tačan akko v pripada stanju."""
    violations = []
    for task in tasks:
        for state_id in STATE_IDS:
            state = STATE_SKILLS[state_id]
            expected = int(task.diag_skill in state)
            for choice, _ in enumerate_outcomes(task, state):
                solution = solve_consistent(task, state, choice)
                if grade_solution(task, solution)["correct"] != expected:
                    violations.append((task.task_id, state_id, choice))
    return violations


def frcsub_comparison(tasks, qmatrix):
    """Automatski Q-red naspram originalne Q-matrice (S1–S8 = V1–V8)."""
    rows = []
    for task in sorted(tasks, key=lambda t: int(t.frcsub_item[1:])):
        number = int(task.frcsub_item[1:])
        original = {f"V{k + 1}" for k, x in enumerate(qmatrix.iloc[number - 1]) if x}
        extra = sorted(task.q - original)
        missing = sorted(original - task.q)
        notes = [FRCSUB_NOTES.get((task.frcsub_item, v), "") for v in extra + missing]
        rows.append({
            "zadatak": task.frcsub_item, "tekst": task.text, "tačan odgovor": to_text(task.correct),
            "original": ", ".join(sorted(original)), "automatski": ", ".join(sorted(task.q)),
            "samo automatski": ", ".join(extra), "samo original": ", ".join(missing),
            "poklapa se": not extra and not missing,
            "objašnjenje": " ".join(n for n in notes if n),
        })
    return pd.DataFrame(rows)


def balanced_students(students_df):
    """Isti broj učenika iz svakog stanja (najmanji broj po stanju, prvi po redu)."""
    per_state = int(students_df["state_id"].value_counts().min())
    return set(students_df.groupby("state_id", sort=False).head(per_state)["student_id"])


def oracle_iita(responses_df, tasks_df, students_df=None):
    """IITA nad odgovorima na dijagnostičkom testu; vraća (ivice, klase, očekivane ivice).

    Ako je zadat students_df, koristi se balansiran uzorak (isti broj učenika po stanju):
    IITA dozvoljava malo kontraprimera kao šum, pa stanja sa više učenika ne smeju da
    pomere rezultat. Kad sva stanja imaju isti broj učenika, uzorak je ceo dataset.
    """
    diag = tasks_df[tasks_df["split"] == "diagnostic"].sort_values("task_id")
    rows = responses_df[responses_df["task_id"].isin(diag["task_id"])]
    if students_df is not None:
        rows = rows[rows["student_id"].isin(balanced_students(students_df))]
    matrix = rows.pivot(index="student_id", columns="task_id", values="correct")[diag["task_id"]]
    _, implications, _ = run_iita(matrix.to_numpy())
    edges, classes = item_hasse(implications, list(diag["diag_skill"]))
    return edges, classes, hasse_edges()


def noise_off(responses_df):
    return bool((responses_df["answer"] == responses_df["answer_clean"]).all())


def dataset_conjunctive(tasks_df, responses_df, students_df):
    """Na samom datasetu: correct == (Q ⊆ stanje) u svakom redu."""
    q_cols = [f"q_{v}" for v in SKILLS]
    q = tasks_df.set_index("task_id")[q_cols].to_numpy()
    q_index = {t: i for i, t in enumerate(tasks_df["task_id"])}
    st = students_df.set_index("student_id")[SKILLS].to_numpy()
    st_index = {s: i for i, s in enumerate(students_df["student_id"])}
    qi = responses_df["task_id"].map(q_index).to_numpy()
    si = responses_df["student_id"].map(st_index).to_numpy()
    expected = (q[qi] <= st[si]).all(axis=1).astype(int)
    return int((responses_df["correct"].to_numpy() != expected).sum())


def dataset_diagnostic(tasks_df, responses_df, students_df):
    diag = tasks_df[tasks_df["split"] == "diagnostic"].set_index("task_id")["diag_skill"]
    rows = responses_df[responses_df["task_id"].isin(diag.index)]
    state = students_df.set_index("student_id")["state_id"]
    expected = [int(skill in skills_of(state[s]))
                for s, skill in zip(rows["student_id"], rows["task_id"].map(diag))]
    return int((rows["correct"].to_numpy() != np.array(expected)).sum())


# ---------------------------------------------------------------- provere 9–12 (familije)

def solves(state, q):
    return set(q) <= set(state)


def transition_coverage(families=None):
    """Za svaki prelaz K → K + v: familije koje stanje posle prelaza rešava, a stanje pre ne."""
    families = FAMILIES if families is None else families
    rows = []
    for u, v, skill in TRANSITIONS:
        before, after = STATE_SKILLS[u], STATE_SKILLS[v]
        covering = [f.id for f in families if solves(after, f.target) and not solves(before, f.target)]
        rows.append({"prelaz": f"{u} → {v}", "nova veština": skill,
                     "familije": ", ".join(covering) or "-", "pokriven": bool(covering)})
    return pd.DataFrame(rows)


def state_separation(families=None):
    """Broj različitih obrazaca (rešava / ne rešava po familijama) među 26 stanja."""
    families = FAMILIES if families is None else families
    patterns = {}
    for state_id in STATE_IDS:
        key = tuple(solves(STATE_SKILLS[state_id], f.target) for f in families)
        patterns.setdefault(key, []).append(state_id)
    return len(patterns), [ids for ids in patterns.values() if len(ids) > 1]


def family_sizes(tasks_df, min_train, min_test, families=None, family_min=None):
    """Broj trening i test zadataka po familiji i da li je iznad minimuma.

    `family_min` (iz configa) može da zada drugačiji minimum za pojedinu familiju.
    """
    counts = tasks_df.groupby(["family", "split"]).size().unstack(fill_value=0)
    family_min = family_min or {}
    rows = []
    for f in families or FAMILIES:
        train = int(counts.loc[f.id].get("train", 0)) if f.id in counts.index else 0
        test = int(counts.loc[f.id].get("test", 0)) if f.id in counts.index else 0
        need_train = family_min.get(f.id, {}).get("train", min_train)
        need_test = family_min.get(f.id, {}).get("test", min_test)
        rows.append({"familija": f.id, "trening": train, "test": test,
                     "minimum": f"{need_train} + {need_test}",
                     "prošlo": train >= need_train and test >= need_test})
    return pd.DataFrame(rows)


def frcsub_membership(frcsub_tasks):
    """Svaki original pripada tačno jednoj FS familiji; Q-red jednak Q-redu familije."""
    by_family = {}
    for f in FS_FAMILIES:
        for z in f.sources:
            by_family.setdefault(z, []).append(f.id)
    rows = []
    for task in sorted(frcsub_tasks, key=lambda t: int(t.frcsub_item[1:])):
        z = task.frcsub_item
        family = FRCSUB_FAMILY.get(z)
        target = next(f.target for f in FS_FAMILIES if f.id == family) if family else set()
        same = set(task.q) == target
        rows.append({
            "zadatak": z, "tekst": task.text, "familija": family or "-",
            "broj familija": len(by_family.get(z, [])),
            "Q zadatka": ", ".join(sorted(task.q)), "Q familije": ", ".join(sorted(target)),
            "isti Q": same,
            "napomena": "" if same else FRCSUB_FAMILY_EXCEPTIONS.get(z, "neobjašnjena razlika"),
        })
    return pd.DataFrame(rows)


def frcsub_membership_ok(table):
    one_family = (table["broj familija"] == 1).all()
    explained = (table["isti Q"] | table["zadatak"].isin(FRCSUB_FAMILY_EXCEPTIONS)).all()
    return bool(one_family and explained)


# ---------------------------------------------------------------- sve provere odjednom

def run_all_checks(config, tasks_df, students_df, responses_df, qmatrix, pytest_result=None):
    """Provere 1–12 (kao u notebooku 05) i dve provere granica za dataset iz configa.

    Vraća listu rečnika {id, description, result, passed} za checks.json.
    """
    from .generate import tasks_from_frame
    families = families_for(config)
    task_objects = tasks_from_frame(tasks_df)
    results = []

    def add(check_id, description, result, passed):
        results.append({"id": check_id, "description": description, "result": result,
                        "passed": bool(passed)})

    if pytest_result is not None:
        add("pytest", "svi automatski testovi", pytest_result[0], pytest_result[1])
    c1 = check_pdf_example()
    add("1", "primer 4 1/4 − 2 3/4 za učenike A–D", ", ".join(c1["dobijeno"]), c1["prošlo"].all())
    c2 = check_bug_examples()
    add("2", "svaka greška daje odgovor iz PDF primera", f"{int(c2['prošlo'].sum())} od {len(c2)}",
        c2["prošlo"].all())
    c3 = check_roundtrip(tasks_df, responses_df)
    add("3", "parse(to_text(x)) == x za zadatke i odgovore", f"{c3} grešaka", c3 == 0)
    c4a, c4b = conjunctive_violations(task_objects), dataset_conjunctive(tasks_df, responses_df, students_df)
    add("4", "tačno akko Q-red ⊆ stanje (iscrpno i na datasetu)", f"{len(c4a)} + {c4b} odstupanja",
        not c4a and c4b == 0)
    diagnostic = [t for t in task_objects if t.split == "diagnostic"]
    c5a, c5b = diagnostic_violations(diagnostic), dataset_diagnostic(tasks_df, responses_df, students_df)
    add("5", "dijagnostički zadatak za v tačan akko v ∈ stanje", f"{len(c5a)} + {c5b} odstupanja",
        not c5a and c5b == 0)
    frcsub = [t for t in task_objects if t.split == "frcsub"]
    c6 = frcsub_comparison(frcsub, qmatrix)
    add("6", "FrcSub 20: automatski Q-red naspram originala, razlike objašnjene",
        f"{int(c6['poklapa se'].sum())} od 20 isto, ostale objašnjene",
        (c6["poklapa se"] | (c6["objašnjenje"] != "")).all())
    edges, _, expected = oracle_iita(responses_df, tasks_df, students_df)
    raw, _, _ = oracle_iita(responses_df, tasks_df)
    per_state = int(students_df["state_id"].value_counts().min())
    add("7", "oracle IITA vraća 10 strelica Haseovog dijagrama (balansirano po stanju)",
        f"{len(edges & expected)} od {len(expected)} strelica, {len(edges - expected)} viška "
        f"({per_state} učenika po stanju); svi učenici: {len(raw & expected)} od {len(expected)}, "
        f"{len(raw - expected)} viška", edges == expected)
    add("8", "šum isključen: answer == answer_clean", "da" if noise_off(responses_df) else "ne",
        noise_off(responses_df))
    fs = [f for f in families if f.id.startswith("FS")]
    cov_fs = int(transition_coverage(fs)["pokriven"].sum())
    cov_all = int(transition_coverage(families)["pokriven"].sum())
    add("9", "svaki od 47 prelaza ima familiju koja ga pokriva",
        f"samo FS {cov_fs}/47, svih {len(families)} {cov_all}/47", cov_all == len(TRANSITIONS))
    sep_fs, _ = state_separation(fs)
    sep_all, _ = state_separation(families)
    add("10", "svih 26 stanja se razlikuje po obrascu rešavanja familija",
        f"samo FS {sep_fs}/26, svih {len(families)} {sep_all}/26", sep_all == len(STATE_IDS))
    c11 = family_sizes(tasks_df, config["min_train_per_family"], config["min_test_per_family"],
                       families, config.get("family_min"))
    add("11", "svaka familija ima dovoljno trening i test zadataka",
        f"{int(c11['prošlo'].sum())} od {len(c11)} familija", c11["prošlo"].all())
    c12 = frcsub_membership(frcsub)
    add("12", "svaki FrcSub zadatak u tačno jednoj FS familiji, isti Q (uz izuzetke)",
        f"{int(c12['isti Q'].sum())} od 20 isti Q, ostali objašnjeni", frcsub_membership_ok(c12))
    generated = [t for t in task_objects if t.split in ("train", "test")]
    outside = [t.task_id for t in generated if not within_limits(t, config.get("limits"))]
    add("13", "granice iz configa (zajednički imenilac, proizvod kod convert)",
        f"{len(outside)} zadataka izvan granica", not outside)
    fixed = {t.text for t in task_objects if t.split in ("diagnostic", "frcsub")}
    overlap = [t.task_id for t in generated if t.text in fixed]
    add("14", "nijedan trening/test zadatak nije jednak dijagnostičkom ili FrcSub zadatku",
        f"{len(overlap)} preklapanja", not overlap)
    return results
