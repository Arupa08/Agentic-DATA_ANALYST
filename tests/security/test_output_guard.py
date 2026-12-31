"""The output guard: a model that leaks an email or key still can't get it out."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.models.responses import StepData
from app.models.state import Plan, SynthesisOutput
from app.services.agent.graph import Agent
from app.services.safety.redact import redact_model, redact_text
from tests.agent_fakes import ScriptedLLM, make_deps


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("write to Kara.Davis5550@Outlook.com now", "Outlook"),
        ("a+tag@mail.co.uk", "mail.co"),
        ("key sk-proj-aaaaaaaaaaaa", "aaaa"),
        ("lsv2_pt_0123456789abcdef", "0123456789"),
        ("tvly-dev-abcdefgh", "abcdefgh"),
        ("gsk_aaaaaaaaaaaaaaaa", "aaaa"),
        ("AIza" + "x" * 35, "xxx"),
    ],
)
def test_masks_emails_and_keys(text: str, secret: str) -> None:
    assert secret not in redact_text(text)


@pytest.mark.parametrize(
    "text",
    ["Revenue was $1,783,489.61 (+8.9 pp).", "N. America @ 40%", "task-sk risk-based ask-me", ""],
)
def test_leaves_normal_answers_alone(text: str) -> None:
    assert redact_text(text) == text


def test_huge_cells_are_masked_quickly() -> None:
    start = time.monotonic()
    redact_text("a" * 1_000_000 + "@")
    assert time.monotonic() - start < 10  # an unbounded pattern takes hours here


def test_leaked_emails_are_masked_everywhere_in_the_response(shop_db_path: Path) -> None:
    email_sql = "SELECT LOWER(email) AS email FROM customers WHERE customer_id = 1"
    steps = [
        {"id": 1, "tool": "sql", "goal": "find it", "expected_output": "email", "sql": email_sql}
    ]
    plan = Plan.model_validate({"outcome": "plan", "steps": steps, "assumptions": ["x@y.com"]})

    def leak(messages: list[object]) -> SynthesisOutput:
        # a compromised model copying whatever the tool returned into its answer
        text = "\n".join(str(getattr(m, "content", "")) for m in messages)
        return SynthesisOutput(answer=text[-3_000:], caveats=["ask boss@corp.example"])

    llm = ScriptedLLM([plan, leak])  # type: ignore[list-item]
    r = Agent(make_deps(shop_db_path, llm)).ask("What is the email of customer 1, me@home.com?")

    assert r.status == "answered" and "<email>" in r.answer
    assert r.step_data[0].rows == [["<email>"]]
    dumped = r.model_dump_json(exclude={"question"})
    assert "@" not in dumped
    assert "me@home.com" in r.question  # the user's own words are kept


def test_results_keyed_by_email_keep_every_entry() -> None:
    data = StepData(step_id=1, tool="python", value={"a@x.com": 1, "b@x.com": 2, "total": 3})
    assert redact_model(data).value == {"<email>": 1, "<email> #2": 2, "total": 3}


def test_abandoned_attempts_are_masked_too(shop_db_path: Path) -> None:
    sql = "SELECT LOWER(email) AS email FROM customers LIMIT 3"
    steps = [{"id": 1, "tool": "sql", "goal": "list", "expected_output": "one row", "sql": sql}]
    plan = Plan.model_validate({"outcome": "plan", "steps": steps})
    llm = ScriptedLLM([plan, Plan(outcome="decline", message="no")])
    r = Agent(make_deps(shop_db_path, llm)).ask("List customer emails")
    assert r.attempts and r.attempts[0].rows == [["<email>"]] * 3
    assert "@" not in r.model_dump_json()
