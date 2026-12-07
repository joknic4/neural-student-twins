"""Provera 1: zadatak 4 1/4 − 2 3/4 iz ekspertskog PDF-a za učenike A–D."""
from twins.checks import check_pdf_example
from twins.families import make_task
from twins.fraction import to_text


def test_pdf_example_students_a_to_d():
    table = check_pdf_example()
    assert list(table["dobijeno"]) == ["-2/4", "2 2/4", "1 2/4", "1 1/2"]
    assert table["prošlo"].all()


def test_pdf_example_q_row_and_answer():
    task = make_task("F10", "subtract", (4, 1, 4), (2, 3, 4))
    assert task.q == {"V2", "V5", "V7", "V8"}
    assert to_text(task.correct) == "1 1/2"
