"""Synthesizer (strong tier): writes the answer from step results. SQL citations and
charts are attached by code from what actually ran, never re-typed by the model.

Every figure the model writes is checked against those results. It gets one corrected try;
after that, code shows the verified result itself instead of the model's text.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from app.models.state import AgentState, Attempt, NodeFn, Plan, StepResult, SynthesisOutput
from app.services.agent.deps import AgentDeps
from app.services.agent.llm import BudgetExceeded, InvalidModelOutput, RateLimited
from app.services.agent.number_check import evidence_values, unsupported_figures
from app.services.agent.prompts import render
from app.services.safety.untrusted import UNTRUSTED_POLICY, neutralize

log = logging.getLogger(__name__)

PLAN_FAILED_ANSWER = (
    "I couldn't work out how to answer this from the available data. "
    "Try rephrasing the question or naming the metric and period you're interested in."
)


def _evidence(question: str, plan: Plan, results: dict[int, StepResult]) -> str:
    # Text outside the wrappers (question, model-written SQL and goals, errors) is
    # neutralized too, so nothing but the wrapper code can emit a real <untrusted> tag.
    parts = [f"Question: {neutralize(question)}"]
    if plan.assumptions:
        listed = "\n".join(f"- {neutralize(a)}" for a in plan.assumptions)
        parts.append(f"Assumptions made:\n{listed}")
    for step in plan.steps:
        res = results.get(step.id)
        header = f"Step {step.id} ({step.tool}): {neutralize(step.goal)}"
        if res is None:
            parts.append(f"{header}\nNOT RUN (an earlier step failed)")
        elif not res.ok:
            parts.append(f"{header}\nFAILED: {neutralize(res.error or '')}")
        else:
            # the plan's SQL, without the row cap the guard adds: the model reported that cap
            # as a limit of the data. A result that does hit it is rejected by the critic.
            sql = f"SQL: {neutralize(step.sql)}\n" if step.sql else ""
            parts.append(f"{header}\n{sql}{res.llm_text}")
    return "\n\n".join(parts)


def synthesis_messages(
    question: str, plan: Plan, results: dict[int, StepResult]
) -> list[BaseMessage]:
    system = render("synthesizer", untrusted_policy=UNTRUSTED_POLICY)
    return [SystemMessage(system), HumanMessage(_evidence(question, plan, results))]


def exhausted_answer(attempts: list[Attempt]) -> str:
    """Deterministic: no model call, so it can't slip in a number nobody verified."""
    lines = [
        f"I couldn't get a result I trust after {len(attempts)} attempt(s), so I'm not "
        "giving a number. What I tried:"
    ]
    for n, attempt in enumerate(attempts, 1):
        step = next((s for s in attempt.plan.steps if s.id == attempt.failed_step_id), None)
        what = step.goal if step else "the plan"
        lines.append(f"{n}. {what}: rejected because {attempt.reason}")
    lines.append("Try narrowing the question (a specific metric, period or segment).")
    return "\n".join(lines)


FALLBACK_ROWS = 12
FALLBACK_CAVEAT = (
    "The written summary didn't match the checked result, so this is the result itself."
)


def _cell(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:,}"
    return "none" if value is None else str(value)


def verified_result(results: dict[int, StepResult]) -> SynthesisOutput | None:
    """Deterministic: the last checked result as text. None if no step returned data."""
    for step_id in sorted(results, reverse=True):
        res = results[step_id]
        columns: list[Any] = res.columns
        rows: list[Any] = res.rows
        if not res.ok or res.tool not in ("sql", "python"):
            continue
        if isinstance(res.value, dict) and "columns" in res.value and "rows" in res.value:
            columns, rows = res.value["columns"], res.value["rows"]
        elif res.value is not None:
            columns, rows = ["result"], [[res.value]]
        if not rows:
            continue
        lines = ["Here is the checked result, straight from the data:"]
        for row in rows[:FALLBACK_ROWS]:
            cells = zip(columns, row, strict=False)
            lines.append("- " + ", ".join(f"{name}: {_cell(v)}" for name, v in cells))
        if len(rows) > FALLBACK_ROWS:
            lines.append(f"(first {FALLBACK_ROWS} of {len(rows)} rows)")
        return SynthesisOutput(answer="\n".join(lines)[:4_000], caveats=[FALLBACK_CAVEAT])
    return None


def write_answer(
    deps: AgentDeps, question: str, plan: Plan, results: dict[int, StepResult]
) -> SynthesisOutput:
    messages = synthesis_messages(question, plan, results)
    evidence = evidence_values(question, plan, results.values())
    failure: Exception = InvalidModelOutput("answer figures don't match the results")
    for attempt in range(2):
        try:
            out = deps.llm.structured(
                "strong",
                SynthesisOutput,
                messages,
                run_name="synthesizer" if attempt == 0 else "synthesizer_retry",
                text_field="answer",  # the answer is display text; citations come from code
            )
        except InvalidModelOutput as exc:
            log.warning("synthesis_rejected", extra={"reason": "invalid_output"})
            failure = exc
            continue
        except (BudgetExceeded, RateLimited):
            if attempt == 0:
                raise
            break  # the results are already verified: show them rather than nothing
        wrong = unsupported_figures(out.answer, evidence)
        if not wrong:
            kept = [c for c in out.caveats if not unsupported_figures(c, evidence)]
            return out.model_copy(update={"caveats": kept})
        log.warning("synthesis_rejected", extra={"reason": "figures", "count": len(wrong)})
        messages = [
            *messages,
            HumanMessage(
                f"Your answer was rejected: these figures are not in the step results: "
                f"{', '.join(wrong[:10])}. Write it again, copying every figure digit for digit."
            ),
        ]
    shown = verified_result(results)
    if shown is None:
        raise failure
    log.warning("synthesis_fallback")
    return shown


def make_synthesizer(deps: AgentDeps) -> NodeFn:
    def synthesizer(state: AgentState) -> AgentState:
        plan = state.get("plan")
        if plan is None:
            return {"synthesis": SynthesisOutput(answer=PLAN_FAILED_ANSWER), "status": "failed"}
        if plan.outcome == "decline":
            # the planner's own explanation; no second model call, no data involved
            return {"synthesis": SynthesisOutput(answer=plan.message or ""), "status": "declined"}
        if plan.outcome == "clarify":
            return {
                "synthesis": SynthesisOutput(answer=plan.message or ""),
                "status": "needs_clarification",
            }
        verdicts = state.get("verdicts", [])
        if verdicts and not verdicts[-1].passed:
            # the critic rejected a step and the replan budget is spent
            answer = exhausted_answer(state.get("attempts", []))
            return {"synthesis": SynthesisOutput(answer=answer), "status": "retries_exhausted"}
        out = write_answer(deps, state["question"], plan, state.get("results", {}))
        log.info("synthesis_done", extra={"replans": state.get("retry_count", 0)})
        return {"synthesis": out, "status": "answered"}

    return synthesizer
