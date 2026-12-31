"""What a public deployment of the UI needs, in plain Python so it can be tested.

The hosted app runs the agent in-process, so the HTTP API's limits don't apply; `DemoGate`
does that job here. Locally every limit is off.
"""

from __future__ import annotations

import logging
import os
import re
import threading

import streamlit as st
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from streamlit.errors import StreamlitAPIException

from app.services.agent.config import get_settings
from app.services.limits import DailyAllowance

log = logging.getLogger(__name__)

# Used unless the host's secrets say otherwise. Groq's free plan caps requests and tokens per
# model, so the two tiers use different models. Planning is what fails most often in the
# evals, so the larger one plans and checks; writing up verified results is the easier job.
PUBLIC_DEFAULTS = {
    "CHEAP_MODEL": "groq:openai/gpt-oss-120b",
    "STRONG_MODEL": "groq:openai/gpt-oss-20b",
    "LLM_MAX_RETRIES": "5",
    "LANGSMITH_TRACING": "false",
    "DEMO_QUESTIONS_PER_DAY": "20",
    "DEMO_QUESTIONS_PER_VISIT": "5",
    "DEMO_MAX_CONCURRENT": "1",
}


class DemoSettings(BaseSettings):
    """None = no limit, the local default."""

    model_config = SettingsConfigDict(env_prefix="DEMO_", extra="ignore")

    questions_per_day: int | None = Field(default=None, ge=1)
    questions_per_visit: int | None = Field(default=None, ge=1)
    max_concurrent: int | None = Field(default=None, ge=1)


class DemoGate:
    """Decides whether a question may run. One per process, shared by every visitor."""

    def __init__(self, settings: DemoSettings) -> None:
        self.settings = settings
        per_day, slots = settings.questions_per_day, settings.max_concurrent
        self._day = DailyAllowance(per_day) if per_day is not None else None
        self._slots = threading.BoundedSemaphore(slots) if slots is not None else None

    @property
    def notice(self) -> str | None:
        s, parts = self.settings, []
        if s.questions_per_visit is not None:
            parts.append(f"{s.questions_per_visit} questions per visit")
        if s.questions_per_day is not None:
            parts.append(f"{s.questions_per_day} a day across all visitors")
        return f"Public demo: up to {' and '.join(parts)}." if parts else None

    def enter(self, asked_this_visit: int) -> str | None:
        """Reserve a run, or say why not. After None, the caller must call `leave` once."""
        per_visit = self.settings.questions_per_visit
        if per_visit is not None and asked_this_visit >= per_visit:
            return f"This demo allows {per_visit} questions per visit, and you've used them."
        if self._slots is not None and not self._slots.acquire(blocking=False):
            return "The demo is answering someone else's question. Try again in a minute."
        if self._day is not None and not self._day.take(1):
            self.leave()
            return "The demo has used up today's questions. It resets at midnight UTC."
        return None

    def leave(self) -> None:
        if self._slots is not None:
            self._slots.release()


def apply_secrets() -> None:
    """Reading any secret makes Streamlit export the top-level ones as environment variables,
    which is where the app's settings look. No secrets file is fine: settings then report
    what is missing."""
    try:
        len(st.secrets)
    except (FileNotFoundError, StreamlitAPIException):
        log.info("no_streamlit_secrets")


def apply_public_defaults() -> None:
    for name, value in PUBLIC_DEFAULTS.items():
        os.environ.setdefault(name, value)


def ensure_database() -> None:
    """Build the demo database if this host doesn't have it (it isn't in git), and refuse to
    serve one that differs from the data card, which the eval answers are based on."""
    from data.generate import DATA_DIR, DEFAULT_OUT, Config, build_database

    path = get_settings().db_path
    if path.exists():
        return
    if path.resolve() != DEFAULT_OUT.resolve():
        raise FileNotFoundError("the configured database doesn't exist")
    digest = build_database(path, Config())
    card = (DATA_DIR / "DATA_CARD.md").read_text(encoding="utf-8")
    expected = re.search(r"\b[0-9a-f]{64}\b", card)
    if expected is None or digest != expected.group():
        path.unlink()
        raise RuntimeError("generated data does not match data/DATA_CARD.md")
    log.info("demo_database_built")
