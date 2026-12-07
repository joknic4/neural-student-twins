"""Funkcije za prikaz: tabele, grafici, test za štampu i HTML pregled.

Sve funkcije samo čitaju gotov dataset i module; ništa ne generišu.
"""
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from IPython.display import HTML

from .bugs import BUGS, CATALOG, FALLBACK
from .families import FAMILIES
from .fraction import to_text
from .skills import (DIFFICULTY_RANK, PREREQUISITES, SKILL_IDS, SKILL_NAMES, SKILLS, STATE_GRAPH,
                     STATE_IDS, STATE_SKILLS, format_skills, skills_of)
from .solver import STEP_LABELS, solve

INK = "#191919"
MUTED = "#666666"
ACCENT = "#257de0"
GOOD_BG = "#e3f2e6"
BAD_BG = "#fbe3e1"
LINE = "#d0d7de"

FAMILY_ORDER = [f.id for f in FAMILIES] + [f"D{k}" for k in range(1, 9)] + ["FrcSub"]
SPLIT_NAMES = {"train": "trening", "test": "test", "diagnostic": "dijagnostički", "frcsub": "FrcSub"}

TABLE_CSS = """
<style>
/* Blok ima sopstvenu belu pozadinu i tamna slova, pa je čitljiv i u tamnoj temi JupyterLab-a. */
.twins {background: #ffffff !important; color: #191919 !important; padding: 8px 10px;
        border-radius: 4px; font-family: Helvetica, Arial, sans-serif;}
.twins table {border-collapse: collapse; font-size: 12px; margin: 6px 0 14px 0;
              background: #ffffff !important; color: #191919 !important;}
.twins tr, .twins tbody tr, .twins tbody tr:nth-child(odd), .twins tbody tr:nth-child(even),
.twins tbody tr:hover {background: #ffffff !important; color: #191919 !important;}
.twins th {text-align: left !important; border-bottom: 1.5px solid #9aa5b1 !important;
           padding: 4px 8px; background: #f6f8fa !important; color: #191919 !important;
           vertical-align: bottom;}
.twins td {text-align: left !important; border-bottom: 1px solid #e1e4e8 !important;
           padding: 3px 8px; vertical-align: top; color: #191919 !important;
           background: transparent !important;}
.twins td.short {white-space: nowrap;}
.twins tr {break-inside: avoid; page-break-inside: avoid;}
@media print {
  .jp-Cell, .jp-OutputArea, .jp-OutputArea-child, .jp-OutputArea-output, .jp-RenderedHTMLCommon
  {break-inside: auto !important; page-break-inside: auto !important;}
  body {font-size: 12px;}
}
.twins td.ok {background: #e3f2e6 !important;}
.twins td.bad {background: #fbe3e1 !important;}
.twins .head {font-size: 13px; margin: 4px 0 4px 0; color: #191919 !important;}
.twins .head b {color: #191919 !important;}
.twins .muted {color: #555555 !important;}
.twins .paper {border: 1px solid #c9d1d9; padding: 10px 16px; margin: 4px 0 8px 0;
               page-break-inside: avoid; background: #ffffff !important;}
</style>
"""


def _html_table(frame, status_col=None, escape=True):
    """DataFrame -> HTML tabela; kolona status_col boji red (tačno / netačno)."""
    cols = [c for c in frame.columns]
    out = ['<table><thead><tr>']
    out += [f"<th>{html.escape(str(c))}</th>" for c in cols]
    out.append("</tr></thead><tbody>")
    for _, row in frame.iterrows():
        out.append("<tr>")
        for c in cols:
            val = row[c]
            text = "" if val is None or (isinstance(val, float) and pd.isna(val)) else str(val)
            text = html.escape(text) if escape else text
            classes = ["short"] if len(text) <= 24 else []
            if status_col is not None and c == status_col:
                classes.append("ok" if text in ("tačno", "da", "prošlo", "True") else "bad")
            cls = f' class="{" ".join(classes)}"' if classes else ""
            out.append(f"<td{cls}>{text}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def show_table(frame, status_col=None):
    return HTML(TABLE_CSS + '<div class="twins">' + _html_table(frame, status_col) + "</div>")


def verdict(x):
    return "tačno" if int(x) == 1 else "netačno"


def rule_label(rule):
    if rule == "correct":
        return "ispravno pravilo"
    if rule == FALLBACK.id or rule.endswith(FALLBACK.id):
        return "rezervno pravilo: preskače korak"
    return BUGS[rule].description if rule in BUGS else rule


# ---------------------------------------------------------------- 1. veštine i stanja

def skill_table():
    prereq = {v: sorted(a for a, b in PREREQUISITES if b == v) for v in SKILLS}
    return pd.DataFrame({
        "oznaka": SKILLS,
        "veština": [SKILL_NAMES[v] for v in SKILLS],
        "naziv u kodu": [SKILL_IDS[v] for v in SKILLS],
        "rang težine": [DIFFICULTY_RANK[v] for v in SKILLS],
        "preduslovi": [", ".join(prereq[v]) or "nema" for v in SKILLS],
    })


def _state_layout():
    """Slojevit raspored kao u notebooku 04 (nivo = broj veština)."""
    graph = STATE_GRAPH
    levels = [sorted(n for n in STATE_IDS if len(STATE_SKILLS[n]) == k) for k in range(9)]
    for _ in range(4):
        for indices, neighbors in [(range(1, len(levels)), graph.predecessors),
                                   (range(len(levels) - 2, -1, -1), graph.successors)]:
            for k in indices:
                relative = {n: j - (len(layer) - 1) / 2 for layer in levels for j, n in enumerate(layer)}

                def barycenter(n):
                    adjacent = list(neighbors(n))
                    return sum(relative[m] for m in adjacent) / len(adjacent) if adjacent else relative[n]

                levels[k].sort(key=lambda n: (barycenter(n), n))
    return {n: ((j - (len(level) - 1) / 2) * 1.7, k)
            for k, level in enumerate(levels) for j, n in enumerate(level)}


def state_label(name):
    skills = STATE_SKILLS[name]
    return "{" + ",".join(v[1:] for v in sorted(skills)) + "}" if skills else "∅"


def draw_state_graph():
    pos = _state_layout()
    fig, ax = plt.subplots(figsize=(10, 9))
    for u, v, skill in STATE_GRAPH.edges(data="skill"):
        (x1, y1), (x2, y2) = pos[u], pos[v]
        ax.annotate("", xy=(x2, y2 - 0.2), xytext=(x1, y1 + 0.2),
                    arrowprops=dict(arrowstyle="-|>", color="#9fb3c8", lw=0.9, mutation_scale=9))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, f"+{skill}", fontsize=8, color=MUTED,
                ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.4))
    for name, (x, y) in pos.items():
        ax.text(x, y, state_label(name), ha="center", va="center", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f3f6f9", ec="#9fb3c8", lw=0.8))
    ax.set_xlim(min(x for x, _ in pos.values()) - 1, max(x for x, _ in pos.values()) + 1)
    ax.set_ylim(-0.6, 8.6)
    ax.axis("off")
    ax.set_title("26 stanja znanja i 47 prelaza (čita se odozdo nagore)", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- 2. familije

def family_table(tasks_df):
    counts = tasks_df.groupby(["family", "split"]).size().unstack(fill_value=0)
    rows = []
    for f in FAMILIES:
        target = sorted(f.target, key=SKILLS.index)
        rows.append({
            "familija": f.id, "opis": f.description, "primer": f.example, "uslov": f.condition,
            "ciljane veštine": ", ".join(target) + (f" ({', '.join(sorted(f.optional))} po potrebi)"
                                                   if f.optional else ""),
            "trening": int(counts.loc[f.id].get("train", 0)), "test": int(counts.loc[f.id].get("test", 0)),
            "izvor": f.source,
        })
    return pd.DataFrame(rows)


def q_text(row):
    return ", ".join(v for v in SKILLS if row[f"q_{v}"]) or "-"


def family_examples(tasks_df, per_family=3):
    rows = []
    for f in FAMILIES:
        part = tasks_df[(tasks_df["family"] == f.id) & (tasks_df["split"] == "train")].head(per_family)
        for _, row in part.iterrows():
            rows.append({"familija": f.id, "zadatak": row["text"], "tačan odgovor": row["correct"],
                         "međukorak": row["correct_intermediate"] or "", "Q-red": q_text(row)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. strategije

def strategy_table():
    return pd.DataFrame({
        "": ["postupak za 4 1/4 − 2 3/4", "veštine", "pozajmljivanje (V5)", "u ovom datasetu"],
        "strategija A: nepravi razlomci": [
            "17/4 − 11/4 = 6/4 = 1 1/2",
            "pretvaranje mešovitog broja u nepravi razlomak (nije među V1–V8), V7, V8",
            "nije potrebno", "nije implementirana (mesto u kodu postoji)"],
        "strategija B: odvajanje celog dela": [
            "(4 − 2) + (1/4 − 3/4) → pozajmi celinu → 1 + (5/4 − 3/4) = 1 2/4 = 1 1/2",
            "V2, V5, V7, V8", "potrebno", "implementirana; FrcSub Q-matrica je napravljena za nju"],
    })


# ---------------------------------------------------------------- 4. trag rešavanja

def trace_frame(trace):
    rows = []
    for k, step in enumerate(trace, 1):
        rows.append({
            "korak": k, "radnja": STEP_LABELS.get(step["step"], step["step"]),
            "veština": step["skill"].replace(",", ", "),
            "ima veštinu": "da" if step["has_skill"] else "ne",
            "pravilo": rule_label(step["rule"]), "međurezultat": step["result"],
        })
    return pd.DataFrame(rows)


def show_trace(task, skills, bug_choice=None, title=""):
    solution = solve(task, skills, bug_choice or {})
    head = (f'<div class="head"><b>{html.escape(title)}</b> stanje {format_skills(skills)}, '
            f'odgovor <b>{to_text(solution.answer)}</b> '
            f'<span class="muted">(tačno: {to_text(task.correct)})</span></div>')
    table = _html_table(trace_frame(solution.trace), status_col="ima veštinu")
    return HTML(TABLE_CSS + '<div class="twins">' + head + table + "</div>")


# ---------------------------------------------------------------- 5. katalog grešaka

def bug_table():
    return pd.DataFrame([{
        "veština": b.skill, "oznaka": b.id, "greška": b.description, "primer": b.example,
        "kada se javlja": b.condition, "izvor": b.source,
    } for b in CATALOG + [FALLBACK]])


# ---------------------------------------------------------------- 6. jedan zadatak, sva stanja

def first_students(students_df):
    """Prvi učenik iz svakog stanja (predstavnik stanja u prikazima)."""
    return students_df.groupby("state_id", sort=False).first().loc[STATE_IDS, "student_id"]


def one_task_all_states(task_id, tasks_df, students_df, responses_df):
    reps = first_students(students_df)
    task = tasks_df.set_index("task_id").loc[task_id]
    q = {v for v in SKILLS if task[f"q_{v}"]}
    sub = responses_df[(responses_df["task_id"] == task_id)
                       & responses_df["student_id"].isin(reps.values)].set_index("student_id")
    rows = []
    for state_id, student_id in reps.items():
        r = sub.loc[student_id]
        state = skills_of(state_id)
        rows.append({
            "stanje": state_label(state_id), "nedostaju za zadatak": ", ".join(sorted(q - state)) or "-",
            "odgovor": r["answer"], "ocena": verdict(r["correct"]),
            "greške": "; ".join(rule_label(b) for b in r["bugs"]) or "-",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 7. test jednog učenika

def print_test(student_id, tasks_df, students_df, responses_df, split="train", limit=12):
    """Zadaci jednog učenika kao papirni test: zaglavlje, zadatak, odgovor, ocena, objašnjenje."""
    student = students_df.set_index("student_id").loc[student_id]
    skills = skills_of(student["state_id"])
    choice = json.loads(student["bug_choice"])
    rows = responses_df[(responses_df["student_id"] == student_id) & (responses_df["split"] == split)]
    rows = rows.merge(tasks_df[["task_id", "family", "text", "correct"]], on="task_id",
                      suffixes=("", "_task"))
    rows["order"] = rows["family"].map(FAMILY_ORDER.index)
    rows = rows.sort_values(["order", "task_id"]).groupby("family", sort=False).head(1).head(limit)
    table = pd.DataFrame({
        "br.": range(1, len(rows) + 1),
        "zadatak": rows["text"].values,
        "odgovor učenika": [f"{a}, međukorak {m}" if isinstance(m, str) and m else a
                            for a, m in zip(rows["answer"], rows["intermediate"])],
        "ocena": [verdict(x) for x in rows["correct"]],
        "tačan odgovor": rows["correct_task"].values,
        "objašnjenje": ["; ".join(rule_label(b) for b in bugs) or "ispravno rešeno"
                        for bugs in rows["bugs"]],
    })
    missing = [v for v in SKILLS if v not in skills]
    head = (
        f'<div class="head"><b>Učenik {student_id}</b> &middot; stanje {student["state_id"]} '
        f'{format_skills(skills)}</div>'
        f'<div class="muted">Nedostaju: {", ".join(missing) or "nijedna veština"}. Izabrane greške: '
        + (", ".join(f"{v}: {html.escape(BUGS[b].description)}" for v, b in choice.items()) or "nema")
        + f'. Rezultat na ovom testu: {int(table["ocena"].eq("tačno").sum())} od {len(table)}.</div>'
    )
    return HTML(TABLE_CSS + '<div class="twins"><div class="paper">' + head
                + _html_table(table, status_col="ocena") + "</div></div>")


# ---------------------------------------------------------------- 8. dijagnostički test

def diagnostic_table(tasks_df, students_df, responses_df, states):
    reps = first_students(students_df)
    diag = tasks_df[tasks_df["split"] == "diagnostic"].sort_values("task_id")
    def with_mid(answer, mid):
        return f"{answer} [{mid}]" if isinstance(mid, str) and mid else answer

    table = pd.DataFrame({
        "zadatak": diag["task_id"].values, "veština": diag["diag_skill"].values,
        "tekst": diag["text"].values,
        "tačan odgovor": [with_mid(a, m) for a, m in zip(diag["correct"], diag["correct_intermediate"])],
    })
    sub = responses_df[responses_df["task_id"].isin(diag["task_id"])]
    for state_id in states:
        r = sub[sub["student_id"] == reps[state_id]].set_index("task_id").loc[diag["task_id"]]
        table[state_label(state_id)] = [
            f"{with_mid(a, m)} ({'tačno' if c else 'netačno'})"
            for a, m, c in zip(r["answer"], r["intermediate"], r["correct"])]
    return table


def show_diagnostic(table):
    """Odgovori stanja obojeni: zeleno tačno, crveno netačno (uz oznaku u tekstu)."""
    return HTML(TABLE_CSS + '<div class="twins" style="font-size: 11px">' + _color_cells(table)
                + "</div>")


def _color_cells(table):
    out = ["<table><thead><tr>"] + [f"<th>{html.escape(str(c))}</th>" for c in table.columns]
    out.append("</tr></thead><tbody>")
    for _, row in table.iterrows():
        out.append("<tr>")
        for c in table.columns:
            text = str(row[c])
            cls = ' class="short"' if len(text) <= 24 else ""
            if text.endswith("(tačno)"):
                cls, text = ' class="ok"', text[:-len(" (tačno)")]
            elif text.endswith("(netačno)"):
                cls = ' class="bad"'
            out.append(f"<td{cls}>{html.escape(text)}</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


# ---------------------------------------------------------------- 9. statistike

def split_counts(tasks_df, responses_df):
    tasks = tasks_df.groupby("split").size()
    responses = responses_df.groupby("split").size()
    order = ["train", "test", "diagnostic", "frcsub"]
    return pd.DataFrame({
        "skup": [SPLIT_NAMES[s] for s in order],
        "zadataka": [int(tasks.get(s, 0)) for s in order],
        "odgovora": [int(responses.get(s, 0)) for s in order],
        "udeo tačnih": [f"{responses_df.loc[responses_df['split'] == s, 'correct'].mean():.1%}"
                        for s in order],
    })


def accuracy_by_state(students_df, responses_df):
    state = students_df.set_index("student_id")["state_id"]
    train = responses_df[responses_df["split"] == "train"]
    acc = train["correct"].groupby(train["student_id"].map(state)).mean().reindex(STATE_IDS)
    fig, ax = plt.subplots(figsize=(11, 3.6))
    x = range(len(acc))
    ax.bar(x, acc.values * 100, color=ACCENT, width=0.7)
    ax.set_xticks(list(x), [state_label(s) for s in acc.index], rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("tačnih odgovora (%)", color=MUTED, fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)
    for i, v in enumerate(acc.values):
        if i in (0, len(acc) - 1):
            ax.text(i, v * 100 + 2, f"{v:.0%}", ha="center", fontsize=8, color=INK)
    ax.set_title("Tačnost na trening zadacima po stanju (stanja poređana po broju veština)",
                 fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    return fig


def top_bugs_by_state(students_df, responses_df, top=3):
    state = students_df.set_index("student_id")["state_id"]
    train = responses_df[responses_df["split"] == "train"][["student_id", "bugs"]]
    exploded = train.assign(state=train["student_id"].map(state)).explode("bugs").dropna(subset=["bugs"])
    rows = []
    for state_id in STATE_IDS:
        part = exploded[exploded["state"] == state_id]["bugs"].value_counts()
        n = (train["student_id"].map(state) == state_id).sum()
        items = [f"{b} ({c / n:.0%})" for b, c in part.head(top).items()]
        rows.append({"stanje": state_label(state_id), "najčešće greške (udeo odgovora)":
                     "; ".join(items) or "nema grešaka"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 10. provere

def checks_table(checks):
    return pd.DataFrame([{"provera": c["id"], "opis": c["description"], "rezultat": c["result"],
                          "status": "prošlo" if c["passed"] else "palo"} for c in checks])


def draw_skill_hasse(edges, title="Haseov dijagram veština"):
    graph = nx.DiGraph(sorted(edges))
    level = {}
    for node in nx.topological_sort(graph):
        level[node] = max((level[p] + 1 for p in graph.predecessors(node)), default=0)
    rows = {}
    for node in sorted(graph, key=lambda n: DIFFICULTY_RANK.get(n.split("=")[0], 0)):
        rows.setdefault(level[node], []).append(node)
    pos = {n: (j - (len(r) - 1) / 2, d) for d, r in rows.items() for j, n in enumerate(r)}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for u, v in graph.edges:
        ax.annotate("", xy=pos[v], xytext=pos[u],
                    arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=1.2, mutation_scale=12,
                                    shrinkA=16, shrinkB=16))
    for n, (x, y) in pos.items():
        ax.text(x, y, n, ha="center", va="center", fontsize=10, color=INK,
                bbox=dict(boxstyle="round,pad=0.4", fc="#f3f6f9", ec="#9fb3c8"))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-0.5, max(level.values()) + 0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=10.5, color=INK)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- HTML pregled

VIEWER_TEMPLATE = """<!doctype html>
<html lang="sr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FrcSub v1: pregled odgovora po stanjima</title>
<style>
body {font-family: Helvetica, Arial, sans-serif; color: #191919; margin: 24px; max-width: 1100px;}
h1 {font-size: 20px; margin: 0 0 4px 0;}
p.lead {color: #666666; margin: 0 0 16px 0; font-size: 13px;}
.controls {display: flex; gap: 16px; align-items: end; margin-bottom: 12px; flex-wrap: wrap;}
label {font-size: 12px; color: #666666; display: block; margin-bottom: 3px;}
select {font-size: 14px; padding: 4px 6px;}
#summary {font-size: 13px; margin: 6px 0 10px 0;}
table {border-collapse: collapse; width: 100%; font-size: 13px;}
th {text-align: left; border-bottom: 1.5px solid #9aa5b1; padding: 5px 8px; background: #f6f8fa;}
td {border-bottom: 1px solid #e1e4e8; padding: 5px 8px; vertical-align: top;}
tr.task {cursor: pointer;}
tr.task:hover td {background: #f3f6f9;}
td.ok {background: #e3f2e6;}
td.bad {background: #fbe3e1;}
tr.trace td {background: #fafbfc; padding: 4px 8px 10px 28px;}
tr.trace table {font-size: 12px;}
.muted {color: #666666;}
</style>
</head>
<body>
<h1>Dataset frcsub_v1: zadaci i odgovori po stanjima znanja</h1>
<p class="lead">Za svako od 26 stanja prikazan je jedan simulirani učenik i svi njegovi zadaci.
Klik na red otvara trag rešavanja: koraci, veštine, primenjeno pravilo i međurezultat.</p>
<div class="controls">
  <div><label for="state">Stanje znanja</label><select id="state"></select></div>
  <div><label for="family">Familija zadataka</label><select id="family"></select></div>
</div>
<div id="summary"></div>
<table>
<thead><tr><th>zadatak</th><th>familija</th><th>skup</th><th>tekst</th><th>tačan odgovor</th>
<th>odgovor učenika</th><th>ocena</th><th>greške</th></tr></thead>
<tbody id="rows"></tbody>
</table>
<script>
const DATA = __DATA__;
const stateSelect = document.getElementById("state");
const familySelect = document.getElementById("family");
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;"}[c]));
DATA.states.forEach(s => stateSelect.add(new Option(`${s.label}  (${s.id})`, s.id)));
familySelect.add(new Option("sve familije", "all"));
DATA.families.forEach(f => familySelect.add(new Option(f, f)));
function render() {
  const state = DATA.states.find(s => s.id === stateSelect.value);
  const fam = familySelect.value;
  const rows = state.responses.filter(r => fam === "all" || r.family === fam);
  const correct = rows.filter(r => r.correct).length;
  document.getElementById("summary").innerHTML =
    `Učenik <b>${esc(state.student)}</b>, veštine ${esc(state.label)}; nedostaju: ${esc(state.missing || "nijedna")}. ` +
    `Tačno ${correct} od ${rows.length}.`;
  const body = document.getElementById("rows");
  body.innerHTML = "";
  rows.forEach(r => {
    const tr = document.createElement("tr");
    tr.className = "task";
    tr.innerHTML = `<td>${esc(r.task_id)}</td><td>${esc(r.family)}</td><td>${esc(r.split)}</td>` +
      `<td>${esc(r.text)}</td><td>${esc(r.correct_answer)}</td><td>${esc(r.answer)}</td>` +
      `<td class="${r.correct ? "ok" : "bad"}">${r.correct ? "tačno" : "netačno"}</td>` +
      `<td>${esc(r.bugs.join("; ") || "-")}</td>`;
    const detail = document.createElement("tr");
    detail.className = "trace";
    detail.hidden = true;
    detail.innerHTML = `<td colspan="8"><table><tr><th>korak</th><th>veština</th><th>ima</th>` +
      `<th>pravilo</th><th>međurezultat</th></tr>` +
      r.trace.map(s => `<tr><td>${esc(s.step)}</td><td>${esc(s.skill)}</td>` +
        `<td>${s.has ? "da" : "ne"}</td><td>${esc(s.rule)}</td><td>${esc(s.result)}</td></tr>`).join("") +
      `</table></td>`;
    tr.addEventListener("click", () => { detail.hidden = !detail.hidden; });
    body.appendChild(tr);
    body.appendChild(detail);
  });
}
stateSelect.addEventListener("change", render);
familySelect.addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def write_viewer(dataset_dir, tasks_df, students_df, responses_df):
    """Samostalan viewer.html: jedan učenik po stanju, podaci ugrađeni kao JSON."""
    reps = first_students(students_df)
    tasks = tasks_df.set_index("task_id")
    states = []
    for state_id, student_id in reps.items():
        rows = responses_df[responses_df["student_id"] == student_id]
        rows = rows.assign(order=rows["task_id"].map(tasks["family"]).map(FAMILY_ORDER.index))
        rows = rows.sort_values(["order", "task_id"])
        state = skills_of(state_id)
        states.append({
            "id": state_id, "label": format_skills(state), "student": student_id,
            "missing": ", ".join(v for v in SKILLS if v not in state),
            "responses": [{
                "task_id": r.task_id, "family": tasks.at[r.task_id, "family"],
                "split": SPLIT_NAMES[r.split], "text": tasks.at[r.task_id, "text"],
                "correct_answer": tasks.at[r.task_id, "correct"], "answer": r.answer,
                "correct": int(r.correct), "bugs": [rule_label(b) for b in r.bugs],
                "trace": [{"step": STEP_LABELS.get(s["step"], s["step"]), "skill": s["skill"],
                           "has": bool(s["has_skill"]), "rule": rule_label(s["rule"]),
                           "result": s["result"]} for s in r.trace],
            } for r in rows.itertuples(index=False)],
        })
    data = {"states": states, "families": FAMILY_ORDER}
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    path = Path(dataset_dir) / "viewer.html"
    path.write_text(VIEWER_TEMPLATE.replace("__DATA__", payload), encoding="utf-8")
    return path
