"""Written figures must come from the checked results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from app.models.state import Plan, StepResult, SynthesisOutput
from app.services.agent.graph import Agent
from app.services.agent.llm import BudgetExceeded, InvalidModelOutput, RateLimited
from app.services.agent.nodes.synthesizer import FALLBACK_CAVEAT, FALLBACK_ROWS, verified_result
from app.services.agent.number_check import evidence_values, unsupported_figures
from tests.agent_fakes import Scripted, ScriptedLLM, make_deps

QUESTION = "What was total revenue in Q3 2025?"
SQL = (
    "SELECT ROUND(SUM(oi.line_total), 2) AS total_revenue FROM orders o JOIN order_items oi "
    "ON oi.order_id = o.order_id WHERE o.status = 'completed' "
    "AND o.order_ts >= '2025-07-01' AND o.order_ts < '2025-10-01'"
)
STEP = {"id": 1, "tool": "sql", "goal": "Q3 revenue", "expected_output": "one row", "sql": SQL}
PLAN = Plan.model_validate({"outcome": "plan", "steps": [STEP], "assumptions": ["net of refunds"]})
RIGHT = SynthesisOutput(answer="Revenue was $1,783,489.61.")
# what the hosted model wrote on the live demo's first question
MISCOPIED = SynthesisOutput(answer="Revenue was $1,178,489.61.")


def table(columns: list[str], rows: list[list[Any]], **kw: Any) -> StepResult:
    return StepResult(
        step_id=1, tool="sql", ok=True, columns=columns, rows=rows, row_count=len(rows), **kw
    )


def wrong_figures(text: str, *results: StepResult, question: str = "") -> list[str]:
    return unsupported_figures(text, evidence_values(question, PLAN, results))


REVENUE = table(["revenue"], [[1783489.61]])
REGIONS = table(["region", "q3", "q4"], [["Europe", 0.052, 0.141], ["Asia", 0.061, 0.07]])


@pytest.mark.parametrize(
    "text",
    [
        "$1,783,489.61",
        "about $1.78 million, or 1.8M",
        "roughly $1,783,000 (1783490 exactly rounded)",
        "1\u202f783\u202f489.61",
        "for July 1 to September 30, 2025 (2025\u201107\u201101 to 2025-09-30)",
        "the top 3 of 2025",
    ],
)
def test_faithful_figures_pass(text: str) -> None:
    assert wrong_figures(text, REVENUE) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$1,178,489.61", ["1,178,489.61"]),
        ("$1,783,498.61", ["1,783,498.61"]),
        ("$1.87 million", ["1.87 million"]),
        ("$1,783,489.61, up 12.5%", ["12.5%"]),
        ("$17,834,896.10", ["17,834,896.10"]),
    ],
)
def test_wrong_figures_are_named(text: str, expected: list[str]) -> None:
    assert wrong_figures(text, REVENUE) == expected


def test_simple_arithmetic_on_results_is_allowed() -> None:
    assert wrong_figures("Europe rose 8.9 pp, from 5.2% to 14.1%", REGIONS) == []
    assert wrong_figures("Europe rose 9.8 pp", REGIONS) == ["9.8"]


def test_figures_from_the_question_count_as_known() -> None:
    assert wrong_figures("above your 5,250 target", REVENUE, question="Did we beat 5,250?") == []


def ask(db: Path, *outputs: Scripted) -> tuple[Any, ScriptedLLM]:
    llm = ScriptedLLM([PLAN, *outputs])
    return Agent(make_deps(db, llm)).ask(QUESTION), llm


def test_miscopied_figure_gets_one_corrected_try(shop_db_path: Path) -> None:
    r, llm = ask(shop_db_path, MISCOPIED, RIGHT)
    assert r.status == "answered" and r.answer == RIGHT.answer
    assert "1,178,489.61" in llm.prompt_text(2)  # told which figure was wrong


@pytest.mark.parametrize(
    "second",
    [MISCOPIED, InvalidModelOutput("x"), RateLimited("quota"), BudgetExceeded("cap")],
)
def test_verified_result_replaces_a_wrong_answer(shop_db_path: Path, second: Scripted) -> None:
    r, _ = ask(shop_db_path, MISCOPIED, second)
    assert r.status == "answered"
    assert "1,783,489.61" in r.answer and "1,178,489.61" not in r.model_dump_json()
    assert r.caveats == [FALLBACK_CAVEAT]


def test_caveat_with_an_unknown_figure_is_dropped(shop_db_path: Path) -> None:
    out = SynthesisOutput(answer=RIGHT.answer, caveats=["net of refunds", "excludes 4,321 rows"])
    r, _ = ask(shop_db_path, out)
    assert r.caveats == ["net of refunds"]


def test_guards_row_cap_is_not_shown_as_a_limit_of_the_data(shop_db_path: Path) -> None:
    capped = SynthesisOutput(answer=RIGHT.answer, caveats=["limited to 5,001 rows"])
    r, llm = ask(shop_db_path, capped)
    assert "LIMIT 5001" in r.sql[0]  # still enforced, and still shown in the SQL that ran
    assert "5001" not in llm.prompt_text(1) and r.caveats == []


def test_verified_result_shapes() -> None:
    many = verified_result({1: table(["n"], [[i] for i in range(40)])})
    assert many is not None and f"(first {FALLBACK_ROWS} of 40 rows)" in many.answer
    scalar = StepResult(step_id=2, tool="python", ok=True, value=0.5)
    shown = verified_result({1: REVENUE, 2: scalar})
    assert shown is not None and "result: 0.5" in shown.answer
    assert verified_result({1: StepResult(step_id=1, tool="web_search", ok=True)}) is None
