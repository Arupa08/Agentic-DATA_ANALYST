"""Retrieval eval: do the right knowledge notes come back? Offline and free.

    uv run python -m evals.retrieval            # scores, and every miss
    uv run python -m evals.retrieval --check    # exit 1 below the gate (CI runs this)

This measures retrieval only. Whether the notes improve *answers* is a separate, live
question: `python -m evals.run_evals --rag`.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from app.services.rag.corpus import load_notes
from app.services.rag.retriever import Retriever, build_retriever

CASES_PATH = Path(__file__).resolve().parent / "retrieval_cases.yaml"
TOP_K = 3
# regression gate, a little under the measured score; raise it when retrieval improves
MIN_RECALL = 0.85


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3)
    needs: list[str]


@dataclass(frozen=True)
class CaseResult:
    case: RetrievalCase
    got: list[str]

    @property
    def recall(self) -> float:
        return len(set(self.case.needs) & set(self.got)) / len(self.case.needs)

    @property
    def reciprocal_rank(self) -> float:
        ranks = [i for i, note_id in enumerate(self.got, 1) if note_id in self.case.needs]
        return 1 / ranks[0] if ranks else 0.0


@dataclass(frozen=True)
class Scores:
    cases: int
    hit_rate: float  # at least one needed note came back
    recall: float  # share of needed notes that came back
    mrr: float  # how near the top the first needed note was
    clean_empty: float  # of questions needing nothing, how many got nothing


def load_retrieval_cases(path: Path = CASES_PATH) -> list[RetrievalCase]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = [RetrievalCase.model_validate(c) for c in raw["cases"]]
    known = {n.id for n in load_notes()}
    if unknown := sorted({i for c in cases for i in c.needs} - known):
        raise ValueError(f"cases name notes that don't exist: {unknown}")
    return cases


def run(retriever: Retriever, cases: list[RetrievalCase], k: int = TOP_K) -> list[CaseResult]:
    return [CaseResult(c, [n.id for n in retriever.search(c.question, k)]) for c in cases]


def score(results: list[CaseResult]) -> Scores:
    needing = [r for r in results if r.case.needs]
    empty = [r for r in results if not r.case.needs]
    n = len(needing)
    return Scores(
        cases=len(results),
        hit_rate=sum(r.recall > 0 for r in needing) / n,
        recall=sum(r.recall for r in needing) / n,
        mrr=sum(r.reciprocal_rank for r in needing) / n,
        clean_empty=sum(not r.got for r in empty) / len(empty) if empty else 1.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--check", action="store_true", help=f"fail if recall < {MIN_RECALL}")
    args = parser.parse_args()

    results = run(build_retriever(), load_retrieval_cases())
    s = score(results)
    print(
        f"{s.cases} cases, top {TOP_K}: hit rate {s.hit_rate:.1%}, recall {s.recall:.1%}, "
        f"MRR {s.mrr:.2f}, empty when nothing applies {s.clean_empty:.1%}"
    )
    for r in results:
        if r.case.needs and r.recall < 1:
            missing = sorted(set(r.case.needs) - set(r.got))
            print(f"MISS   {r.case.question!r}: missing {missing}, got {r.got}")
        elif not r.case.needs and r.got:
            print(f"EXTRA  {r.case.question!r}: got {r.got}")
    if args.check and s.recall < MIN_RECALL:
        sys.exit(f"recall {s.recall:.1%} is below the gate of {MIN_RECALL:.0%}")


if __name__ == "__main__":
    main()
