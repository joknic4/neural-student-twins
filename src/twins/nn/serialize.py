"""Pretvaranje reda iz dataseta u niz za mrežu i čitanje izlaza mreže.

Jedan red (učenik × zadatak) postaje jedan niz:

    <S> 0 1 0 0 0 0 1 0 <T> <subtract> 4 3/6 - 3 5/6 <A> (4-3)+(3/6-5/6) ; ... ; 1 4/6 <EOS>

- posle <S>: 8 bitova stanja (V1 … V8);
- posle <T>: token vrste zadatka i zadatak zapisan iz brojeva (ne iz srpskog teksta);
- posle <A>: samo međurezultati iz traga, odvojeni sa " ; ", a poslednji segment je odgovor.
Nazivi koraka, veštine, pravila i greške ne ulaze u niz.
"""
from ..fraction import grade, parse, to_text
from ..skills import SKILLS
from ..solver import EXACT_FORM_KINDS, expert_solution

STATE, TASK, ANSWER, EOS, PAD = "<S>", "<T>", "<A>", "<EOS>", "<PAD>"
KINDS = ["subtract", "convert", "reduce", "expand", "borrow"]
KIND_TOKENS = {kind: f"<{kind}>" for kind in KINDS}
SEPARATOR = " ; "


def normalize(text):
    """Unicode minus u ASCII i bez razmaka oko operacija: '(4 − 3) + 4/6' -> '(4-3)+4/6'."""
    return text.replace(" − ", "-").replace(" + ", "+").replace("−", "-")


def state_text(bits):
    """8 bitova stanja, odvojenih razmakom."""
    return " ".join(str(int(b)) for b in bits)


def task_text(task):
    """Zadatak zapisan iz brojeva, u stilu tasks.text.

    subtract: '4 3/6 - 3 5/6'; convert: '2 = ?/3' (isti zapis koji rešavač koristi u
    tragu); reduce: '12/18'; expand: '3/4 , 1/8'; borrow: '3 2/5'.
    """
    if task.kind == "subtract":
        return f"{to_text(task.a)} - {to_text(task.b)}"
    if task.kind == "convert":
        return f"{task.a.w} = ?/{task.b.d}"
    if task.kind == "expand":
        return f"{to_text(task.a)} , {to_text(task.b)}"
    if task.kind in ("reduce", "borrow"):
        return to_text(task.a)
    raise ValueError(f"nepoznata vrsta zadatka: {task.kind}")


def prompt_text(bits, task):
    """Deo niza koji mreža dobija na ulazu (do i uključujući <A>)."""
    return f"{STATE} {state_text(bits)} {TASK} {KIND_TOKENS[task.kind]} {task_text(task)} {ANSWER}"


# Pravila zapisa segmenta po nivou detalja i koraku rešavanja.
# Nivo "basic" je zapis međurezultata kakav je u tragu. Kasnije razlaganje računa
# (npr. "3/4=15/20" kod zajedničkog imenioca) dodaje se kao novi nivo:
#     STEP_FORMATTERS["detailed"] = {"common_denominator": funkcija(step, task) -> str}
# bez menjanja ostatka koda. Koraci bez pravila uvek koriste osnovni zapis.
STEP_FORMATTERS = {"basic": {}}


def format_step(step, task=None, detail="basic"):
    """Tekst jednog segmenta traga za dati korak rešavanja."""
    formatter = STEP_FORMATTERS.get(detail, {}).get(step["step"])
    if formatter is None:
        return normalize(step["result"])
    return formatter(step, task)


def trace_segments(trace, answer, task=None, detail="basic"):
    """Međurezultati iz traga; ako poslednji nije odgovor, odgovor se dopisuje.

    Vraća (segmenti, da li je odgovor dopisan).
    """
    segments = [format_step(step, task, detail) for step in trace]
    answer = normalize(answer)
    if not segments or segments[-1] != answer:
        return segments + [answer], True
    return segments, False


def completion_text(segments):
    """Deo niza koji mreža treba da napiše (posle <A>)."""
    return " " + SEPARATOR.join(segments) + f" {EOS}"


def serialize(bits, task, trace, answer, detail="basic"):
    """Ceo niz za jedan red dataseta. Vraća (tekst, da li je odgovor dopisan)."""
    segments, appended = trace_segments(trace, answer, task, detail)
    return prompt_text(bits, task) + completion_text(segments), appended


def parse_output(text):
    """Čita izlaz mreže (tekst posle <A>).

    Vraća (koraci, odgovor). Odgovor je None ako nema <EOS>, ako je izlaz prazan ili
    ako se poslednji segment ne može pročitati kao broj.
    """
    if EOS not in text:
        body = text.strip()
        return ([s.strip() for s in body.split(";") if s.strip()] if body else []), None
    body = text.split(EOS, 1)[0].strip()
    steps = [s.strip() for s in body.split(";") if s.strip()]
    if not steps:
        return [], None
    try:
        parse(steps[-1])
    except ValueError:
        return steps, None
    return steps, steps[-1]


# ---------------------------------------------------------------- ocena izlaza mreže

_V3_SEGMENTS = {}


def expert_v3_segment(task):
    """Pozicija i tekst segmenta koji rešavač sa svim veštinama upiše u koraku V3.

    Kod zadataka sa međukorakom međukorak je deo traga, pa se njegova tačnost proverava
    preko ovog segmenta, na istoj poziciji u tragu. Vraća (pozicija, segment) ili None.
    """
    key = (task.kind, tuple(task.a), tuple(task.b) if task.b is not None else None)
    if key not in _V3_SEGMENTS:
        trace = expert_solution(task).trace
        found = [(i, normalize(s["result"])) for i, s in enumerate(trace)
                 if s["step"] == "simplify_before"]
        _V3_SEGMENTS[key] = found[0] if found else None
    return _V3_SEGMENTS[key]


def grade_output(task, steps, answer):
    """Ocena izlaza mreže istim kodom kao u generatoru (vrednost i oblik: fraction.grade).

    Kod zadataka sa međukorakom (V3) traži se i da trag na mestu koraka V3 ima tačan
    međukorak (isti segment kao kod rešavača sa svim veštinama). Pozicija je bitna: isti
    tekst može slučajno da se pojavi kasnije u tragu, posle druge greške.
    Nečitljiv odgovor (None) je netačan. Vraća 0 ili 1.
    """
    if answer is None:
        return 0
    try:
        number = parse(answer)
    except ValueError:
        return 0
    result = grade(number, task.correct, exact=task.kind in EXACT_FORM_KINDS)
    ok = result["value_ok"] and result["form_ok"]
    if task.correct_intermediate is not None:
        expected = expert_v3_segment(task)
        ok = ok and expected is not None and len(steps) > expected[0] \
            and steps[expected[0]] == expected[1]
    return int(ok)


def state_bits(skills):
    """Skup veština -> lista od 8 bitova (V1 … V8)."""
    return [int(v in skills) for v in SKILLS]
