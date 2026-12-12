"""Korišćenje blizanca: zadaju se veštine i zadatak, blizanac piše trag kao učenik iz tog stanja.

Tok: veštine + zadatak -> ulaz do <A> -> mreža piše token po token -> trag do <EOS> ->
odgovor je poslednji segment -> ocena istim kodom kao u generatoru. Uz svaki izlaz se
proverava da li je takav trag moguć za to stanje i koja greška iz kataloga ga objašnjava.
"""
import html
import re
from dataclasses import dataclass, field

from ..bugs import BUGS, FALLBACK
from ..families import make_task
from ..fraction import Number, parse, to_text, value
from ..show import TABLE_CSS
from ..skills import PREREQUISITES, SKILL_NAMES, SKILLS, STATE_IDS, STATE_SKILLS, format_skills, state_id
from ..solver import enumerate_outcomes, solve_consistent
from .generate import generate_batch
from .serialize import completion_text, grade_output, parse_output, prompt_text, state_bits
from .serialize import trace_segments

TASK_FORMATS = [
    ("oduzimanje", "4 1/4 - 2 3/4"),
    ("ceo broj kao razlomak (convert)", "2 = ?/3"),
    ("skraćivanje (reduce)", "skrati 12/18"),
    ("proširivanje na zajednički imenilac (expand)", "prosiri 3/4 , 1/8"),
    ("pozajmljivanje celine (borrow)", "pozajmi 3 2/5"),
]


class TwinInputError(ValueError):
    """Neispravan unos (veštine ili zadatak); poruka je namenjena čitaocu."""


# ---------------------------------------------------------------- unos

def parse_skills(skills):
    """Veštine kao brojevi ili oznake -> frozenset oznaka V1 … V8.

    Prihvata (2, 7), [2, 7], {2, 7}, 7, "2, 7", "2 7", "V2,V7" i {"V2", "V7"};
    prazno ((), set(), "") znači da učenik nema nijednu veštinu.
    """
    if isinstance(skills, int):
        items = [skills]
    elif isinstance(skills, str):
        items = [s for s in re.split(r"[,\s]+", skills.strip().strip("(){}[]")) if s]
    else:
        items = list(skills)
    result = set()
    for item in items:
        name = str(item).strip().upper()
        if name.isdigit():
            name = f"V{name}"
        if name not in SKILLS:
            raise TwinInputError(f"Nepoznata veština: {item}. Veštine su brojevi od 1 do 8 "
                                 f"(npr. (2, 7)).")
        result.add(name)
    return frozenset(result)


def check_state(skills):
    """Vraća oznaku stanja; ako skup veština nije jedno od 26 stanja, jasna poruka."""
    sid = state_id(skills)
    if sid in STATE_SKILLS:
        return sid
    missing = sorted({f"{b} traži {a}" for a, b in PREREQUISITES if b in skills and a not in skills})
    distance = {s: len(STATE_SKILLS[s] ^ set(skills)) for s in STATE_IDS}
    best = min(distance.values())
    nearest = [format_skills(STATE_SKILLS[s]) for s in STATE_IDS if distance[s] == best]
    reason = f" Nedostaju preduslovi: {', '.join(missing)}." if missing else \
        " Ovaj profil nije na nekoj od putanja učenja u grafu."
    raise TwinInputError(
        f"Stanje {format_skills(skills)} nije u prostoru znanja (26 stanja iz grafa)." + reason
        + f" Najbliža dozvoljena stanja: {'; '.join(nearest)}.")


def _number(text):
    try:
        return parse(text.strip())
    except ValueError:
        raise TwinInputError(f"Broj „{text.strip()}“ ne može da se pročita.") from None


def _format_help():
    return " Primeri formata: " + "; ".join(f"{name}: „{example}“" for name, example in TASK_FORMATS)


def parse_task(text):
    """Tekst zadatka -> Task (tačan odgovor i Q-red računa rešavač)."""
    raw = text.strip()
    low = raw.lower()
    try:
        if low.startswith("skrati"):
            a = _number(raw[len("skrati"):])
            if a.w != 0 or a.n <= 0 or a.n >= a.d:
                raise TwinInputError("Za skraćivanje se zadaje pravi razlomak, npr. „skrati 12/18“.")
            kind, b = "reduce", None
        elif low.startswith(("prosiri", "proširi")):
            parts = raw.split(None, 1)[1].split(",") if " " in raw else []
            if len(parts) != 2:
                raise TwinInputError("Za proširivanje se zadaju dva razlomka, npr. „prosiri 3/4 , 1/8“.")
            a, b = _number(parts[0]), _number(parts[1])
            kind = "expand"
        elif low.startswith("pozajmi"):
            a = _number(raw[len("pozajmi"):])
            if a.w < 1 or a.n <= 0:
                raise TwinInputError("Za pozajmljivanje se zadaje mešoviti broj, npr. „pozajmi 3 2/5“.")
            kind, b = "borrow", None
        elif re.search(r"=\s*\?\s*/", raw):
            match = re.fullmatch(r"\s*(\d+)\s*=\s*\?\s*/\s*(\d+)\s*", raw)
            if not match:
                raise TwinInputError("Format za ceo broj kao razlomak je „2 = ?/3“.")
            a, b = Number(int(match.group(1)), 0, 1), Number(0, 0, int(match.group(2)))
            kind = "convert"
        else:
            parts = re.split(r"\s[-−]\s", raw)
            if len(parts) != 2:
                raise TwinInputError(f"Zadatak „{raw}“ ne može da se pročita." + _format_help())
            a, b = _number(parts[0]), _number(parts[1])
            if value(a) < value(b):
                raise TwinInputError("Rezultat oduzimanja ne sme biti negativan.")
            kind = "subtract"
        for x in (a, b):
            if x is not None and x.d <= 0:
                raise TwinInputError("Imenilac mora biti veći od 0.")
        return make_task("ask", kind, a, b, task_id=f"ask:{kind}:{raw}")
    except TwinInputError:
        raise
    except (ValueError, AssertionError, ZeroDivisionError):
        raise TwinInputError(f"Zadatak „{raw}“ ne može da se pročita." + _format_help()) from None


# ---------------------------------------------------------------- odgovori

@dataclass
class TwinAnswer:
    steps: list
    answer: str | None
    correct: int
    possible: bool
    explanation: str


@dataclass
class TwinResult:
    skills: frozenset
    state_id: str
    task: object
    prompt: str
    greedy: bool
    answers: list = field(default_factory=list)


def _bug_text(bug_id):
    if bug_id in BUGS:
        return BUGS[bug_id].description
    skill = bug_id.split("_")[0]
    return f"preskače korak ({skill}, rezervno pravilo)"


def possible_traces(task, skills):
    """Tragovi koje rešavač daje za stanje (sve kombinacije grešaka) -> greške koje ih daju."""
    traces = {}
    for choice, _ in enumerate_outcomes(task, skills):
        variants = [choice] + [{**choice, skill: FALLBACK.id} for skill in choice]
        for variant in variants:
            solution = solve_consistent(task, skills, variant)
            segments, _ = trace_segments(solution.trace, to_text(solution.answer))
            traces.setdefault(completion_text(segments), list(solution.bugs))
    return traces


def solve(model, tokenizer, skills, task_text, n=5, greedy=False, seed=0):
    """Blizanac iz stanja sa datim veštinama rešava zadatak.

    greedy=True: jedan, najverovatniji odgovor. Inače n uzoraka (različiti učenici iz
    istog stanja). Vraća TwinResult; neispravan unos podiže TwinInputError.
    """
    skills = parse_skills(skills)
    sid = check_state(skills)
    task = parse_task(task_text)
    prompt = prompt_text(state_bits(skills), task)
    count = 1 if greedy else max(1, int(n))
    outputs = generate_batch(model, tokenizer, [prompt] * count,
                             mode="greedy" if greedy else "sample", seed=seed)
    traces = possible_traces(task, skills)
    result = TwinResult(skills, sid, task, prompt, greedy)
    for output in outputs:
        steps, answer = parse_output(output)
        correct = grade_output(task, steps, answer)
        possible = output in traces
        if answer is None:
            explanation = "nečitljiv izlaz"
        elif correct:
            explanation = "tačno rešeno"
        elif possible:
            explanation = "; ".join(_bug_text(b) for b in traces[output]) or "nije greška iz kataloga"
        else:
            explanation = "nije greška iz kataloga"
        result.answers.append(TwinAnswer(steps, answer, correct, possible, explanation))
    return result


# ---------------------------------------------------------------- prikaz

def _skills_line(skills):
    have = ", ".join(f"{v} ({SKILL_NAMES[v].lower()})" for v in SKILLS if v in skills) or "nijednu"
    lack = ", ".join(v for v in SKILLS if v not in skills) or "nijedna"
    return have, lack


def _task_line(task):
    return task.text, to_text(task.correct)


def render_html(result):
    """Rezultat kao HTML (zaglavlje, ulaz u mrežu, tabela odgovora)."""
    have, lack = _skills_line(result.skills)
    text, correct = _task_line(result.task)
    rows = []
    for k, a in enumerate(result.answers, 1):
        status = "tačno" if a.correct else "netačno"
        rows.append(
            f"<tr><td class='short'>{k}</td><td>{html.escape(' → '.join(a.steps))}</td>"
            f"<td class='short'><b>{html.escape(a.answer or '-')}</b></td>"
            f"<td class='short {'ok' if a.correct else 'bad'}'>{status}</td>"
            f"<td class='short'>{'da' if a.possible else 'ne'}</td>"
            f"<td>{html.escape(a.explanation)}</td></tr>")
    mode = "najverovatniji odgovor (greedy)" if result.greedy else f"{len(result.answers)} uzoraka"
    head = (
        f"<div class='head'><b>Stanje {result.state_id}</b> {format_skills(result.skills)} "
        f"&middot; {mode}</div>"
        f"<div class='muted'>Ima: {html.escape(have)}. Fali: {html.escape(lack)}.</div>"
        f"<div class='head'>Zadatak: <b>{html.escape(text)}</b> &middot; tačan odgovor: "
        f"<b>{html.escape(correct)}</b></div>"
        f"<div class='muted'>Ulaz u mrežu: <code>{html.escape(result.prompt)}</code></div>")
    table = ("<table><thead><tr><th>#</th><th>trag (koraci)</th><th>odgovor</th><th>ocena</th>"
             "<th>moguć za stanje</th><th>objašnjenje</th></tr></thead><tbody>"
             + "".join(rows) + "</tbody></table>")
    return TABLE_CSS + "<div class='twins'>" + head + table + "</div>"


def render_text(result):
    """Rezultat kao tekst za terminal."""
    have, lack = _skills_line(result.skills)
    text, correct = _task_line(result.task)
    lines = [f"Stanje {result.state_id} {format_skills(result.skills)}",
             f"  ima: {have}", f"  fali: {lack}",
             f"Zadatak: {text}   tačan odgovor: {correct}",
             f"Ulaz u mrežu: {result.prompt}", ""]
    header = f"{'#':>2}  {'odgovor':<10} {'ocena':<8} {'moguć':<6} trag / objašnjenje"
    lines += [header, "-" * len(header)]
    for k, a in enumerate(result.answers, 1):
        lines.append(f"{k:>2}  {(a.answer or '-'):<10} {('tačno' if a.correct else 'netačno'):<8} "
                     f"{('da' if a.possible else 'ne'):<6} {' -> '.join(a.steps)}")
        lines.append(f"{'':>2}  {'':<10} {'':<8} {'':<6} ({a.explanation})")
    return "\n".join(lines)


def render_error_html(error):
    return (TABLE_CSS + "<div class='twins'><div class='head'><b>Neispravan unos</b></div>"
            f"<div>{html.escape(str(error))}</div></div>")


def ask_html(model, tokenizer, skills, task_text, n=5, greedy=False, seed=0):
    """Za ćeliju u notebooku: HTML rezultat ili jasna poruka za neispravan unos."""
    try:
        return render_html(solve(model, tokenizer, skills, task_text, n=n, greedy=greedy, seed=seed))
    except TwinInputError as error:
        return render_error_html(error)


def render_test_html(model, tokenizer, skills, task_texts, seed=0):
    """Mali papirni test za jednog blizanca: zadatak, trag, odgovor, ocena i ukupan skor."""
    skills = parse_skills(skills)
    sid = check_state(skills)
    rows, score = [], 0
    for k, text in enumerate(task_texts, 1):
        result = solve(model, tokenizer, skills, text, greedy=True, seed=seed)
        a = result.answers[0]
        score += a.correct
        rows.append(
            f"<tr><td class='short'>{k}</td><td class='short'>{html.escape(result.task.text)}</td>"
            f"<td>{html.escape(' → '.join(a.steps))}</td>"
            f"<td class='short'><b>{html.escape(a.answer or '-')}</b></td>"
            f"<td class='short {'ok' if a.correct else 'bad'}'>{'tačno' if a.correct else 'netačno'}</td>"
            f"<td>{html.escape(a.explanation)}</td></tr>")
    have, lack = _skills_line(skills)
    head = (f"<div class='head'><b>Test za blizanca iz stanja {sid}</b> {format_skills(skills)} "
            f"&middot; rezultat: <b>{score} od {len(task_texts)}</b></div>"
            f"<div class='muted'>Ima: {html.escape(have)}. Fali: {html.escape(lack)}.</div>")
    table = ("<table><thead><tr><th>br.</th><th>zadatak</th><th>trag</th><th>odgovor</th>"
             "<th>ocena</th><th>objašnjenje</th></tr></thead><tbody>" + "".join(rows)
             + "</tbody></table>")
    return TABLE_CSS + "<div class='twins'><div class='paper'>" + head + table + "</div></div>"


def usage_flow_html():
    """Šema korišćenja blizanca: od veština i zadatka do ocenjenog odgovora."""
    steps = [
        ("1. korisnik zadaje", "veštine (npr. V2, V7) i zadatak (npr. 4 1/4 - 2 3/4)"),
        ("2. ulaz u mrežu", "&lt;S&gt; 0 1 0 0 0 0 1 0 &lt;T&gt; &lt;subtract&gt; 4 1/4 - 2 3/4 &lt;A&gt;"),
        ("3. mreža piše", "token po token, svaki sledeći na osnovu svih prethodnih"),
        ("4. trag", "(4-2)+(1/4-3/4) ; (4-2)+(3/4-1/4) ; (4-2)+2/4 ; 2 2/4 &lt;EOS&gt;"),
        ("5. odgovor", "poslednji segment traga: 2 2/4"),
        ("6. ocena", "istim kodom kao u generatoru: netačno (fali V5 i V8)"),
    ]
    rows = "".join(
        f"<tr><td><div class='fbox'><b>{title}</b><br>{text}</div></td></tr>"
        + ("<tr><td class='arrow'>&darr;</td></tr>" if k < len(steps) - 1 else "")
        for k, (title, text) in enumerate(steps))
    css = """
<style>
.twins table.flow {border-collapse: separate; margin: 6px 0 10px 0;}
.twins table.flow td {border: none !important; padding: 2px 6px; text-align: left !important;}
.twins .fbox {border: 1.5px solid #257de0; border-radius: 6px; padding: 6px 10px;
              background: #f3f7fd !important; color: #191919 !important; font-size: 12px;}
.twins .arrow {color: #555555 !important; font-size: 16px; padding-left: 40px !important;}
</style>
"""
    return TABLE_CSS + css + "<div class='twins'><table class='flow'>" + rows + "</table></div>"
