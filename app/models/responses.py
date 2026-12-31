"""What the agent returns for one question: the API's response body and the UI's data."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from app.models.knowledge import Source
from app.models.state import Attempt, Plan, Status, Verdict


class Chart(BaseModel):
    # PNG bytes travel as base64 in JSON (the API), and are decoded back on the way in
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    png: bytes
    alt_text: str


class StepData(BaseModel):
    """A step's output, capped, for the UI's "how I got here" panel and for grading."""

    step_id: int
    tool: str
    columns: list[str] = []
    rows: list[list[Any]] = []
    value: Any = None


class StepSummary(BaseModel):
    id: int
    tool: str
    goal: str
    ok: bool | None  # None = not run
    error: str | None = None
    row_count: int = 0


class AgentResponse(BaseModel):
    request_id: str
    question: str
    status: Status
    answer: str
    assumptions: list[str] = []
    caveats: list[str] = []
    sql: list[str] = []  # exactly what executed, from the tool, not from the model
    charts: list[Chart] = []
    sources: list[Source] = []  # knowledge notes given to the planner, attached by code
    plan: Plan | None = None  # the final plan
    steps: list[StepSummary] = []
    attempts: list[Attempt] = []  # abandoned plans and why
    verdicts: list[Verdict] = []
    replans: int = 0
    step_data: list[StepData] = []
    cost_usd: float = 0.0
    total_tokens: int = 0
    unpriced_calls: bool = False
    latency_ms: int = 0
    prompt_version: str = ""  # set by the agent
    trace_id: str | None = None  # the LangSmith root run id, when tracing is on
