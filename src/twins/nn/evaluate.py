"""Provera mreže po paru (stanje, zadatak).

Metrike:
1. čitljivo: iz izlaza se može pročitati odgovor;
2. ocena se poklapa: tačno/netačno kao kod generatora za to stanje;
3. moguće za stanje: odgovor (i ceo trag) je u skupu koji rešavač daje za to stanje,
   za sve kombinacije grešaka (mreža ne zna koju je grešku izabrao konkretan učenik);
4. sanity: kod stanja sa svim veštinama, odgovor je tačno jednak tačnom odgovoru.
"""
import pandas as pd

from ..bugs import BUGS_BY_SKILL, FALLBACK
from ..fraction import to_text
from ..skills import skills_of
from ..solver import enumerate_outcomes, expert_solution, solve_consistent
from .generate import generate_batch
from .serialize import completion_text, normalize, parse_output, prompt_text, trace_segments
from .serialize import grade_output, state_bits

FULL_STATE = "s12345678"
METRICS = ["readable", "grade_match", "answer_possible", "trace_possible"]
METRIC_NAMES = {
    "readable": "čitljivo",
    "grade_match": "ocena se poklapa",
    "answer_possible": "odgovor moguć za stanje",
    "trace_possible": "trag moguć za stanje",
}

_POSSIBLE = {}


def possible_outcomes(task, state_id):
    """Skup odgovora i skup celih tragova koje rešavač daje za stanje i zadatak.

    Za svaku veštinu koja se aktivira probaju se sve greške iz kataloga i rezervno
    pravilo "preskoči korak"; odgovor se računa kao u generatoru (solve_consistent).
    """
    key = (state_id, task.task_id)
    if key in _POSSIBLE:
        return _POSSIBLE[key]
    skills = skills_of(state_id)
    choices = []
    for choice, _ in enumerate_outcomes(task, skills):
        choices.append(choice)
        for skill in choice:
            choices.append({**choice, skill: FALLBACK.id})
    answers, traces = set(), set()
    for choice in choices:
        solution = solve_consistent(task, skills, choice)
        answer = to_text(solution.answer)
        segments, _ = trace_segments(solution.trace, answer)
        answers.add(normalize(answer))
        traces.add(completion_text(segments))
    _POSSIBLE[key] = (answers, traces)
    return _POSSIBLE[key]


def generator_answer(task):
    """Odgovor koji generator daje za učenika sa svim veštinama (npr. 7/6, a ne 1 1/6)."""
    return normalize(to_text(expert_solution(task).answer))


def add_generator_match(result, tasks):
    """Dodaje kolonu exact_generator već sačuvanom rezultatu (bez ponovnog generisanja)."""
    result = result.copy()
    result["exact_generator"] = [a == generator_answer(tasks[t])
                                 for a, t in zip(result["answer"], result["task_id"])]
    return result


def evaluate_pairs(model, tokenizer, frame, tasks, mode="greedy", batch_size=512):
    """Greedy izlaz mreže za svaki jedinstven par (stanje, zadatak) iz frame-a i metrike po paru."""
    pairs = frame.drop_duplicates(["state_id", "task_id"])[
        ["state_id", "task_id", "family", "kind", "split", "correct"]].reset_index(drop=True)
    prompts = [prompt_text(state_bits(skills_of(s)), tasks[t])
               for s, t in zip(pairs["state_id"], pairs["task_id"])]
    outputs = generate_batch(model, tokenizer, prompts, mode=mode, batch_size=batch_size)
    rows = []
    for (state_id, task_id), output in zip(zip(pairs["state_id"], pairs["task_id"]), outputs):
        task = tasks[task_id]
        steps, answer = parse_output(output)
        answers, traces = possible_outcomes(task, state_id)
        rows.append({
            "output": output.replace(" <EOS>", "").strip(),
            "answer": answer,
            "readable": answer is not None,
            "net_correct": grade_output(task, steps, answer),
            "answer_possible": answer in answers if answer is not None else False,
            "trace_possible": output in traces,
            "exact_correct": answer == to_text(task.correct),
            "exact_generator": answer == generator_answer(task),
        })
    result = pd.concat([pairs, pd.DataFrame(rows)], axis=1)
    result["grade_match"] = result["net_correct"] == result["correct"]
    return result


def summarize(result):
    """Metrike ukupno, po stanju i po familiji, plus sanity za stanje sa svim veštinama."""
    def table(group):
        return {str(k): {m: round(float(v[m].mean()), 4) for m in METRICS} | {"pairs": int(len(v))}
                for k, v in result.groupby(group)}

    full = result[result["state_id"] == FULL_STATE]
    per_state = result.groupby("state_id")[METRICS].mean()
    return {
        "overall": {m: round(float(result[m].mean()), 4) for m in METRICS} | {"pairs": int(len(result))},
        # Prosek po stanju: svako stanje ista težina (stanja mogu imati različit broj parova).
        "state_mean": {m: round(float(per_state[m].mean()), 4) for m in METRICS},
        "by_state": table("state_id"),
        "by_family": table("family"),
        # Sanity: stanje sa svim veštinama. Glavna mera je poklapanje sa odgovorom koji
        # generator daje za takvog učenika (npr. 7/6); kanonski zapis (1 1/6) je dodatno.
        "sanity_full_state": {
            "overall": round(float(full["exact_generator"].mean()), 4) if len(full) else None,
            "by_family": {str(k): round(float(v["exact_generator"].mean()), 4)
                          for k, v in full.groupby("family")},
            "canonical_overall": round(float(full["exact_correct"].mean()), 4) if len(full) else None,
            "canonical_by_family": {str(k): round(float(v["exact_correct"].mean()), 4)
                                    for k, v in full.groupby("family")},
        },
    }
