"""The public Streamlit deployment: limits, first-start database, and the entry script."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from app.services.agent import config as agent_config
from app.services.agent.graph import Agent
from app.views import ask_support, hosting
from app.views.hosting import PUBLIC_DEFAULTS, DemoGate, DemoSettings
from tests.agent_fakes import ScriptedLLM, make_deps
from tests.services.agent.test_agent_graph import ANSWER, sql_plan

testing = pytest.importorskip("streamlit.testing.v1")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    import streamlit as st

    before = dict(os.environ)
    for name in (*PUBLIC_DEFAULTS, "GROQ_API_KEY", ask_support.API_URL_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setitem(agent_config.Settings.model_config, "env_file", None)
    agent_config.get_settings.cache_clear()
    st.cache_resource.clear()
    yield
    os.environ.clear()
    os.environ.update(before)  # the entry script sets defaults for the whole process
    agent_config.get_settings.cache_clear()
    st.cache_resource.clear()


# ---------------------------------------------------------------- limits


def test_no_limits_locally(clean_env: None) -> None:
    gate = DemoGate(DemoSettings())
    assert gate.notice is None
    assert [gate.enter(n) for n in range(100)] == [None] * 100


def test_limits_per_visit_per_day_and_at_once() -> None:
    gate = DemoGate(DemoSettings(questions_per_day=2, questions_per_visit=5, max_concurrent=1))
    assert gate.notice == (
        "Public demo: up to 5 questions per visit and 2 a day across all visitors."
    )
    assert "per visit" in str(gate.enter(5))
    assert gate.enter(0) is None
    assert "someone else" in str(gate.enter(0))  # refused, and not counted against the day
    gate.leave()
    assert gate.enter(1) is None
    gate.leave()
    for _ in range(2):  # a refusal must give the slot back, or the demo would lock up
        assert "today's questions" in str(gate.enter(0))


# ---------------------------------------------------------------- database


def _use_db(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    settings = make_deps(path, ScriptedLLM([]), database_url=f"sqlite:///{path}").settings
    monkeypatch.setattr(hosting, "get_settings", lambda: settings)


def test_missing_database_is_built_and_matches_the_data_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "shop.db"
    _use_db(monkeypatch, path)
    with pytest.raises(FileNotFoundError):  # never invents a database the owner configured
        hosting.ensure_database()
    monkeypatch.setattr("data.generate.DEFAULT_OUT", path)
    hosting.ensure_database()
    assert path.stat().st_size > 1_000_000
    built = path.stat().st_mtime_ns
    hosting.ensure_database()
    assert path.stat().st_mtime_ns == built  # left alone when present


def test_wrong_data_is_not_served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "shop.db"

    def wrong(out: Path, _: Any) -> str:
        out.write_bytes(b"x")
        return "0" * 64

    _use_db(monkeypatch, path)
    monkeypatch.setattr("data.generate.DEFAULT_OUT", path)
    monkeypatch.setattr("data.generate.build_database", wrong)
    with pytest.raises(RuntimeError, match="does not match"):
        hosting.ensure_database()
    assert not path.exists()


# ---------------------------------------------------------------- entry script and config


def test_only_the_hosted_config_listens_beyond_this_machine() -> None:
    def address(path: str) -> str:
        return str(tomllib.loads((ROOT / path).read_text(encoding="utf-8"))["server"]["address"])

    assert address(".streamlit/config.toml") == "localhost"
    assert address("hosted/.streamlit/config.toml") == "0.0.0.0"  # noqa: S104


def test_hosted_app_answers_then_enforces_the_visit_limit(
    clean_env: None, shop_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_" + "x" * 20)
    monkeypatch.setenv("DEMO_QUESTIONS_PER_VISIT", "1")  # the host's value wins over the default
    monkeypatch.setattr(hosting, "ensure_database", lambda: None)
    agent = Agent(make_deps(shop_db_path, ScriptedLLM([sql_plan(), ANSWER])))
    monkeypatch.setattr(ask_support, "make_agent", lambda: agent)

    at = testing.AppTest.from_file(str(ROOT / "hosted" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    captions = "\n".join(c.value for c in at.caption)
    assert "up to 1 questions per visit and 20 a day" in captions
    assert "groq:openai/gpt-oss-120b" in captions and "gsk_" not in captions

    at.button(key="example_0").click().run()
    assert not at.exception and ANSWER.answer in [t.value for t in at.text]
    at.button(key="example_1").click().run()
    assert "per visit" in at.warning[0].value  # and the scripted model wasn't called again


def test_hosted_app_without_a_key_explains_itself(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hosting, "ensure_database", lambda: None)
    at = testing.AppTest.from_file(str(ROOT / "hosted" / "streamlit_app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    assert "settings are incomplete" in at.error[0].value
