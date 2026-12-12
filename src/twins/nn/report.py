"""Tabele i grafici za notebook 07. Samo čitaju sačuvan model i rezultate."""
import html

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import HTML

from ..show import TABLE_CSS, state_label
from ..skills import STATE_IDS, skills_of
from .evaluate import METRIC_NAMES, METRICS, possible_outcomes
from .generate import generate_batch
from .serialize import parse_output, prompt_text, state_bits

INK, MUTED = "#191919", "#666666"
# Kategorijske boje u fiksnom redosledu (plava, narandžasta, tirkizna, ljubičasta).
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
SPLITS = {"test": "test", "diagnostic": "dijagnostički", "frcsub": "FrcSub"}


def pct(x):
    return f"{100 * x:.1f}%"


# ---------------------------------------------------------------- 1. ulaz i izlaz

def row_table(row):
    """Jedan red iz dataseta: odakle dolazi i kako izgleda kao niz."""
    return pd.DataFrame([
        {"deo": "učenik", "vrednost": f"{row['student_id']} (stanje {row['state_id']})"},
        {"deo": "zadatak", "vrednost": f"{row['task_id']} (familija {row['family']}, vrsta {row['kind']})"},
        {"deo": "stanje (ulaz)", "vrednost": " ".join(str(b) for b in row["bits"]) + "  (V1 … V8)"},
        {"deo": "odgovor učenika", "vrednost": row["answer"]},
        {"deo": "ceo niz", "vrednost": row["text"]},
    ])


def token_table(tokenizer, text):
    """Tokeni jednog niza sa ID-jevima, u redovima po 16."""
    tokens = [tokenizer.tokens[i] for i in tokenizer.encode(text)]
    ids = tokenizer.encode(text)
    rows = []
    for start in range(0, len(tokens), 16):
        rows.append({"pozicije": f"{start}–{min(start + 15, len(tokens) - 1)}",
                     "tokeni": " | ".join("␣" if t == " " else t for t in tokens[start:start + 16]),
                     "ID-jevi": " ".join(str(i) for i in ids[start:start + 16])})
    return pd.DataFrame(rows)


def vocab_table(tokenizer):
    return pd.DataFrame([{"ID": i, "token": "␣ (razmak)" if t == " " else t}
                         for i, t in enumerate(tokenizer.tokens)])


# ---------------------------------------------------------------- 2. arhitektura

def config_table(config, parameters):
    rows = [
        ("n_layer", config.n_layer, "broj transformer blokova"),
        ("d_model", config.d_model, "dužina vektora za svaki token"),
        ("n_head", config.n_head, "broj glava pažnje u bloku"),
        ("d_ff", config.d_ff, "širina skrivenog sloja u MLP-u"),
        ("dropout", config.dropout, "udeo nasumično isključenih veza pri treniranju"),
        ("context", config.context, "najduži niz koji mreža vidi (najduži u datasetu + 16)"),
        ("vocab_size", config.vocab_size, "broj različitih tokena"),
        ("parametara", f"{parameters:,}".replace(",", " "), "ukupan broj brojeva koje mreža uči"),
    ]
    return pd.DataFrame(rows, columns=["parametar", "vrednost", "značenje"])


def parts_table():
    return pd.DataFrame([
        {"deo": "embedding tokena", "šta radi": "svaki token (cifra, razlomačka crta, <A> …) pretvara u vektor od 128 brojeva koji mreža uči"},
        {"deo": "embedding pozicije", "šta radi": "dodaje vektor za mesto u nizu, jer je redosled bitan (12 i 21 nisu isto)"},
        {"deo": "pažnja (attention)", "šta radi": "svaki token gleda prethodne tokene i uzima informaciju od onih koji su mu važni, npr. cifra odgovora gleda brojeve iz zadatka i bitove stanja; kauzalna maska zabranjuje gledanje unapred"},
        {"deo": "MLP", "šta radi": "posle pažnje, obrada svakog tokena posebno (dva linearna sloja sa GELU između)"},
        {"deo": "LayerNorm i residual", "šta radi": "drže brojeve u stabilnom opsegu; blok samo dodaje izmenu na ulaz, što olakšava učenje dublje mreže"},
        {"deo": "izlaz", "šta radi": "vektor poslednjeg sloja pretvara u ocenu za svaki od 30 tokena; najveća ocena (ili uzorak) je sledeći token"},
    ])


# ---------------------------------------------------------------- 3. treniranje

def loss_mask_view(tokenizer, text):
    """Tokeni jednog niza: plavo se računa u loss, sivo ne."""
    ids = tokenizer.encode(text)
    answer_at = ids.index(tokenizer.answer_id)
    cells = []
    for position, token_id in enumerate(ids):
        token = tokenizer.tokens[token_id]
        shown = "␣" if token == " " else html.escape(token)
        counted = position > answer_at
        style = ("background:#dcebfb;color:#191919;border:1px solid #257de0" if counted
                 else "background:#f0f0f0;color:#666666;border:1px solid #d0d0d0")
        cells.append(f'<span style="display:inline-block;margin:2px;padding:2px 5px;'
                     f'font-family:Menlo,monospace;font-size:12px;{style}">{shown}</span>')
    legend = ('<div style="margin-top:6px;font-size:12px;color:#191919">'
              '<span style="background:#dcebfb;border:1px solid #257de0;padding:0 6px">plavo</span> '
              'računa se u loss (trag i odgovor, uključujući &lt;EOS&gt;) &middot; '
              '<span style="background:#f0f0f0;border:1px solid #d0d0d0;padding:0 6px">sivo</span> '
              'ne računa se (stanje, zadatak, &lt;A&gt;)</div>')
    return HTML(TABLE_CSS + '<div class="twins">' + "".join(cells) + legend + "</div>")


def training_plot(log):
    """Levo: train i val loss po epohi. Desno: val metrike po epohi."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax in (left, right):
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.set_xlabel("epoha", color=MUTED)
    left.plot(log["epoch"], log["train_loss"], color=COLORS[0], lw=2, marker="o", ms=4, label="trening")
    left.plot(log["epoch"], log["val_loss"], color=COLORS[1], lw=2, marker="o", ms=4, label="validacija")
    left.set_title("Loss (cross-entropy posle <A>)", loc="left", fontsize=10.5, color=INK)
    left.legend(frameon=False)
    for color, metric in zip(COLORS, METRICS):
        right.plot(log["epoch"], 100 * log[f"val_{metric}"], color=color, lw=2, marker="o", ms=4,
                   label=METRIC_NAMES[metric])
    right.set_ylim(0, 102)
    right.set_ylabel("%", color=MUTED)
    right.set_title("Validacione metrike (greedy, 1000 primera)", loc="left", fontsize=10.5, color=INK)
    right.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def log_table(log):
    table = log[["epoch", "train_loss", "val_loss"] + [f"val_{m}" for m in METRICS] + ["seconds"]].copy()
    table.columns = ["epoha", "train loss", "val loss"] + [METRIC_NAMES[m] for m in METRICS] + ["sekundi"]
    for col in ["train loss", "val loss"]:
        table[col] = table[col].map(lambda x: f"{x:.4f}")
    for m in METRICS:
        table[METRIC_NAMES[m]] = table[METRIC_NAMES[m]].map(pct)
    table["sekundi"] = table["sekundi"].map(lambda x: f"{x:.0f}")
    return table


# ---------------------------------------------------------------- 4. rezultati

def overall_table(metrics):
    """Metrike po skupu: ukupno (svaki par ista težina) i prosek po stanju (svako stanje ista težina)."""
    rows = []
    for split, name in SPLITS.items():
        result = metrics["results"][split]
        overall = result["overall"]
        rows.append({"skup": name, "računato": "ukupno", "parova": overall["pairs"],
                     **{METRIC_NAMES[m]: pct(overall[m]) for m in METRICS}})
        if "state_mean" in result:
            rows.append({"skup": name, "računato": "prosek po stanju", "parova": overall["pairs"],
                         **{METRIC_NAMES[m]: pct(result["state_mean"][m]) for m in METRICS}})
    return pd.DataFrame(rows)


def goals_table(metrics, sanity_goal=0.95, diagnostic_goal=0.90):
    """Ciljevi v2: sanity po familiji (stanje sa svim veštinama) i ocena na dijagnostičkom testu."""
    sanity = metrics["results"]["test"]["sanity_full_state"]["by_family"]
    below = sorted((v, k) for k, v in sanity.items() if v < sanity_goal)
    diag = metrics["results"]["diagnostic"]
    rows = [
        {"cilj": f"sanity stanja sa svim veštinama ≥ {pct(sanity_goal)} po familiji (test, odgovor kao kod generatora)",
         "dobijeno": f"{len(sanity) - len(below)} od {len(sanity)} familija; najniže "
                     + (", ".join(f"{k} {pct(v)}" for v, k in below[:4]) if below else "nijedna ispod cilja"),
         "postignut": "da" if not below else "ne"},
        {"cilj": f"ocena se poklapa na dijagnostičkom testu ≥ {pct(diagnostic_goal)}",
         "dobijeno": f"ukupno {pct(diag['overall']['grade_match'])}, prosek po stanju "
                     f"{pct(diag.get('state_mean', diag['overall'])['grade_match'])}",
         "postignut": "da" if diag["overall"]["grade_match"] >= diagnostic_goal else "ne"},
    ]
    return pd.DataFrame(rows)


def group_table(metrics, split, group):
    data = metrics["results"][split][group]
    keys = STATE_IDS if group == "by_state" else list(data)
    rows = []
    for key in keys:
        if key not in data:
            continue
        label = state_label(key) if group == "by_state" else key
        rows.append({("stanje" if group == "by_state" else "familija"): label,
                     "parova": data[key]["pairs"],
                     **{METRIC_NAMES[m]: pct(data[key][m]) for m in METRICS}})
    return pd.DataFrame(rows)


def worst(metrics, split, group, metric="grade_match", n=3):
    data = metrics["results"][split][group]
    ordered = sorted(data.items(), key=lambda kv: kv[1][metric])[:n]
    return [(state_label(k) if group == "by_state" else k, v[metric]) for k, v in ordered]


def sanity_table(metrics):
    """Stanje sa svim veštinama po familiji: isto kao generator i isto kao kanonski zapis."""
    sanity = metrics["results"]["test"]["sanity_full_state"]
    canonical = sanity.get("canonical_by_family", sanity["by_family"])
    return pd.DataFrame([{"familija": k, "isto kao odgovor generatora": pct(v),
                          "isto kao kanonski zapis (tasks.correct)": pct(canonical[k])}
                         for k, v in sanity["by_family"].items()])


# ---------------------------------------------------------------- 5. primeri

def pdf_example(model, tokenizer, task, students, samples=5, seed=0):
    """Greedy i nekoliko uzorkovanih izlaza za zadatak, za date učenike (ime, stanje)."""
    rows = []
    for name, state_id in students:
        prompt = prompt_text(state_bits(skills_of(state_id)), task)
        greedy = generate_batch(model, tokenizer, [prompt], mode="greedy")[0]
        sampled = generate_batch(model, tokenizer, [prompt] * samples, mode="sample",
                                 seed=seed + len(rows))
        answers, _ = possible_outcomes(task, state_id)
        for kind, output in [("greedy", greedy)] + [(f"uzorak {i + 1}", o) for i, o in enumerate(sampled)]:
            answer = parse_output(output)[1]
            rows.append({
                "učenik": f"{name} {state_label(state_id)}", "način": kind,
                "trag mreže": output.replace(" <EOS>", "").strip(),
                "odgovor": answer if answer is not None else "nečitljivo",
                "moguć za stanje": "da" if answer in answers else "ne",
            })
    return pd.DataFrame(rows)



# ---------------------------------------------------------------- 6. gde mreža greši

def error_examples(result, tasks_df, state_id, families, per_family=2):
    """Primeri gde stanje sa datim veštinama nije dalo tačan odgovor (greedy)."""
    tasks = tasks_df.set_index("task_id")
    column = "exact_generator" if "exact_generator" in result else "exact_correct"
    wrong = result[(result["state_id"] == state_id) & (~result[column])
                   & result["family"].isin(families)]
    wrong = wrong.groupby("family").head(per_family)
    return pd.DataFrame({
        "familija": wrong["family"].values,
        "zadatak": wrong["task_id"].map(tasks["text"]).values,
        "tačan odgovor": wrong["task_id"].map(tasks["correct"]).values,
        "trag mreže": wrong["output"].values,
    })


def unseen_kinds_table(frame, result):
    """Vrste zadataka po skupu: koliko ih ima u treningu i koliko je mreža tačna na njima."""
    train_kinds = frame[frame["split"] == "train"]["kind"].value_counts()
    rows = []
    for kind, part in result.groupby("kind"):
        rows.append({"vrsta zadatka": kind,
                     "trening odgovora": int(train_kinds.get(kind, 0)),
                     "parova u proveri": len(part),
                     METRIC_NAMES["grade_match"]: pct(part["grade_match"].mean()),
                     METRIC_NAMES["answer_possible"]: pct(part["answer_possible"].mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- podela podataka

FLOW_CSS = """
<style>
.twins table.flow {border-collapse: separate; margin: 6px 0 10px 0;}
.twins table.flow td {border: none !important; padding: 2px 6px; vertical-align: middle;
                      text-align: center !important;}
.twins .fbox {border: 1.5px solid #257de0; border-radius: 6px; padding: 6px 10px;
              background: #f3f7fd !important; color: #191919 !important; font-size: 12px;
              white-space: nowrap; text-align: center;}
.twins .fbox.used {border-color: #00a888; background: #eefaf6 !important;}
.twins .arrow {color: #555555 !important; font-size: 16px;}
</style>
"""


def split_parts(frame, val_fraction=0.05, seed=0):
    """Trening deo podeljen kao u treningu: (učenje, validacija). Ista funkcija kao u train.py."""
    from .data import split_train_val
    return split_train_val(frame, val_fraction, seed)


def split_flow_html(frame, tasks_df):
    """Dijagram: svi zadaci -> trening (učenje / validacija) | test | dijagnostički | FrcSub."""
    learn, val = split_parts(frame)
    count = tasks_df["split"].value_counts()

    def box(title, line, used=False):
        css = "fbox used" if used else "fbox"
        return f"<div class='{css}'><b>{title}</b><br>{line}</div>"

    total = box("svi zadaci", f"{len(tasks_df)} jedinstvenih")
    train = box("trening", f"{count['train']} zadataka")
    learn_box = box("učenje (95%)", f"{learn['task_id'].nunique()} zadataka", used=True)
    val_box = box("validacija (5%)", f"{val['task_id'].nunique()} zadataka")
    test_box = box("test", f"{count['test']} zadataka")
    diag_box = box("dijagnostički", f"{count['diagnostic']} zadataka, neviđeni")
    frc_box = box("FrcSub 20", f"{count['frcsub']} originalnih zadataka")
    arrow = "<td class='arrow'>&rarr;</td>"
    rows = [
        f"<tr><td rowspan='5'>{total}</td><td rowspan='5' class='arrow'>&rarr;</td>"
        f"<td rowspan='2'>{train}</td>{arrow}<td>{learn_box}</td></tr>",
        f"<tr>{arrow}<td>{val_box}</td></tr>",
        f"<tr><td>{test_box}</td><td></td><td></td></tr>",
        f"<tr><td>{diag_box}</td><td></td><td></td></tr>",
        f"<tr><td>{frc_box}</td><td></td><td></td></tr>",
    ]
    legend = ("<div class='muted'>Zeleno: na ovome mreža uči. Plavo: služi samo za proveru; "
              "mreža te zadatke nikad ne vidi u učenju.</div>")
    return HTML(TABLE_CSS + FLOW_CSS + "<div class='twins'><table class='flow'>" + "".join(rows)
                + "</table>" + legend + "</div>")


def split_table(frame, tasks_df):
    """Po skupu: jedinstveni zadaci, odgovori (redovi), učenici i za šta služi."""
    learn, val = split_parts(frame)
    parts = [
        ("učenje (trening bez validacije)", learn, "na ovome mreža uči"),
        ("validacija (5% trening zadataka)", val, "izbor najboljeg modela tokom treninga"),
        ("test", frame[frame["split"] == "test"], "provera na zadacima koje mreža nije videla"),
        ("dijagnostički", frame[frame["split"] == "diagnostic"],
         "čitanje veština blizanca; 32 neviđena zadatka"),
        ("FrcSub 20", frame[frame["split"] == "frcsub"], "kasnije poređenje sa pravim učenicima"),
    ]
    return pd.DataFrame([{"skup": name, "jedinstvenih zadataka": part["task_id"].nunique(),
                          "odgovora (redova)": len(part), "učenika": part["student_id"].nunique(),
                          "parova (stanje, zadatak)": len(part.drop_duplicates(["state_id", "task_id"])),
                          "za šta služi": use} for name, part, use in parts])


def family_split_table(frame, hard_families=()):
    """Po familiji: zadaci u učenju, validaciji i testu, odgovori u učenju, teške familije."""
    learn, val = split_parts(frame)
    test = frame[frame["split"] == "test"]
    families = sorted(set(learn["family"]) | set(val["family"]),
                      key=lambda f: (not f.startswith("FS"), f))
    rows = []
    for family in families:
        rows.append({
            "familija": family,
            "zadataka: učenje": learn.loc[learn["family"] == family, "task_id"].nunique(),
            "validacija": val.loc[val["family"] == family, "task_id"].nunique(),
            "test": test.loc[test["family"] == family, "task_id"].nunique(),
            "odgovora u učenju": int((learn["family"] == family).sum()),
            "više vežbe": "da" if family in hard_families else "",
        })
    return pd.DataFrame(rows)
