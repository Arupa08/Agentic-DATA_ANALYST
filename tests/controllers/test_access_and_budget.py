"""The access token and the daily budget: what a public URL needs beyond rate limits."""

from __future__ import annotations

import datetime as dt
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from app.controllers.budget import UNPRICED_QUESTION_USD, DailyBudget
from app.controllers.config import APISettings
from app.models.responses import AgentResponse
from app.views import ask_support
from tests.controllers.test_api import FakeAgent, client

TOKEN = "fake-" * 6
QUESTION = {"question": "What was revenue?"}


class CostlyAgent(FakeAgent):
    def __init__(self, cost: float, *, unpriced: bool = False) -> None:
        super().__init__()
        self.cost, self.unpriced = cost, unpriced

    def ask(self, question: str, *, tags: tuple[str, ...] = ()) -> AgentResponse:
        update = {"cost_usd": self.cost, "unpriced_calls": self.unpriced}
        return super().ask(question, tags=tags).model_copy(update=update)


# ---------------------------------------------------------------- token


@pytest.mark.parametrize(
    "auth", [None, "", TOKEN, "Bearer", "Bearer wrong", f"Basic {TOKEN}", "Bearer \xe9"]
)
def test_wrong_or_missing_token_is_refused(auth: str | None) -> None:
    agent = FakeAgent()
    headers = {} if auth is None else {"Authorization": auth.encode("latin-1")}
    with client(agent, access_token=TOKEN) as c:
        r = c.post("/ask", json=QUESTION, headers=headers)
        # refused before validation, so an outsider learns nothing about the schema
        invalid = c.post("/ask", json={"nope": 1}, headers=headers)
    assert r.status_code == invalid.status_code == 401
    assert r.headers["WWW-Authenticate"] == "Bearer" and TOKEN not in r.text
    assert agent.questions == []


def test_right_token_is_accepted_and_health_stays_open() -> None:
    with client(access_token=TOKEN) as c:
        r = c.post("/ask", json=QUESTION, headers={"Authorization": f"Bearer {TOKEN}"})
        assert r.status_code == 200
        assert c.get("/health").status_code == 200  # the host's health check has no token


def test_token_setting() -> None:
    def settings(token: str) -> APISettings:
        return APISettings(_env_file=None, access_token=token)  # type: ignore[call-arg, arg-type]

    assert settings("").access_token is None  # compose passes "" when unset
    assert TOKEN not in repr(settings(TOKEN))
    with pytest.raises(ValidationError, match="at least"):
        settings("short")


def test_ui_sends_the_token(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str | None] = []
    payload = FakeAgent().ask("q").model_dump_json()

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("authorization"))
        return httpx.Response(200, content=payload)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(ask_support.httpx, "Client", lambda **_: real_client(transport=transport))
    monkeypatch.setenv(ask_support.API_URL_ENV, "http://api")
    monkeypatch.delenv(ask_support.API_TOKEN_ENV, raising=False)
    ask_support.make_agent().ask("q")
    monkeypatch.setenv(ask_support.API_TOKEN_ENV, TOKEN)
    ask_support.make_agent().ask("q")
    assert seen == [None, f"Bearer {TOKEN}"]


# ---------------------------------------------------------------- daily budget


def test_budget_stops_questions_until_the_next_day() -> None:
    day = [dt.date(2026, 1, 1)]
    budget = DailyBudget(1.0, today=lambda: day[0])
    budget.charge(0.6)
    assert not budget.exhausted()
    budget.charge(0.6)
    assert budget.exhausted()
    day[0] += dt.timedelta(days=1)
    assert not budget.exhausted()


def test_unpriced_models_still_use_up_the_budget() -> None:
    budget = DailyBudget(UNPRICED_QUESTION_USD)
    budget.charge(0.0)
    assert not budget.exhausted()
    budget.charge(0.0, unpriced=True)
    assert budget.exhausted()


@pytest.mark.parametrize("agent", [CostlyAgent(0.6), CostlyAgent(0.0, unpriced=True)])
def test_api_refuses_once_the_budget_is_spent(agent: Any) -> None:
    with client(agent, daily_budget_usd=0.5) as c:
        codes = [c.post("/ask", json=QUESTION).status_code for _ in range(4)]
        last = c.post("/ask", json=QUESTION)
    assert codes[0] == 200 and codes[-1] == 503
    assert "budget" in last.json()["error"] and "$" not in last.text
