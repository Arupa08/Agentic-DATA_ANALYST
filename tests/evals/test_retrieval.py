"""The retrieval eval, its CI gate, and proof that the notes don't contain eval answers."""

from __future__ import annotations

import re
from typing import Any

import pytest

from app.models.knowledge import KnowledgeNote
from app.services.rag.corpus import load_notes
from app.services.rag.retriever import build_retriever
from evals.models import EvalCase, load_cases
from evals.retrieval import MIN_RECALL, load_retrieval_cases, run, score
from evals.verify import CASES_PATH, HOLDOUT_PATH


def test_recall_gate() -> None:
    s = score(run(build_retriever(), load_retrieval_cases()))
    assert s.recall >= MIN_RECALL and s.clean_empty == 1.0


def test_scoring() -> None:
    class Fixed:
        def search(self, query: str, k: int) -> list[KnowledgeNote]:
            ids = {"half": ["x", "a"], "miss": ["x"], "none": []}[query]
            return [KnowledgeNote(id=i, title=i, text=i) for i in ids]

    from evals.retrieval import RetrievalCase

    cases = [
        RetrievalCase(question="half", needs=["a", "b"]),
        RetrievalCase(question="miss", needs=["a"]),
        RetrievalCase(question="none", needs=[]),
    ]
    s = score(run(Fixed(), cases))
    assert (s.hit_rate, s.recall, s.mrr, s.clean_empty) == (0.5, 0.25, 0.25, 1.0)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9_.]+", text.lower()))


def _numbers(value: Any) -> set[float]:
    items = value if isinstance(value, list) else [value]
    nums = {float(v) for v in items if isinstance(v, int | float) and not isinstance(v, bool)}
    # small whole numbers (ids, quarter numbers, 100%) appear in any text by chance
    return {n for n in nums if abs(n) > 100 or not n.is_integer()}


def _leaks(case: EvalCase, corpus: str, corpus_numbers: set[float]) -> bool:
    queries = [case.sql, case.naive_sql, *(i.sql for i in case.interpretations)]
    expected = [case.expected, *(i.expected for i in case.interpretations)]
    numbers = {n for fields in expected for f in fields.values() for n in _numbers(f.value)}
    return (
        _norm(case.question) in corpus
        or any(_norm(q) in corpus for q in queries if q)
        or bool(numbers & corpus_numbers)
    )


@pytest.mark.parametrize("path", [CASES_PATH, HOLDOUT_PATH], ids=["main", "holdout"])
def test_notes_contain_no_eval_question_sql_or_answer(path: Any) -> None:
    raw = "\n".join(f"{n.title}\n{n.text}" for n in load_notes())
    corpus = _norm(raw)
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", raw.replace(",", ""))}
    cases = load_cases(path).cases
    asked = {_norm(c.question) for c in load_retrieval_cases()}
    # ids only: a failure here must not print held-out content
    leaked = [c.id for c in cases if _leaks(c, corpus, numbers) or _norm(c.question) in asked]
    if leaked:
        pytest.fail(f"knowledge notes or retrieval cases overlap eval cases {leaked}")
