"""Entry point for a public demo on Streamlit Community Cloud.

Same pages as the local UI, plus what a public URL needs: secrets from the host, the demo
database built on first start, and question limits that are always on. Setup steps are in
README.md ("Deploy").
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(ROOT)]:  # first, so `app` is this project's package
    sys.path.insert(0, str(ROOT))

from app.views import hosting  # noqa: E402

st.set_page_config(page_title="NL Analytics Agent", page_icon="📊", layout="wide")

hosting.apply_secrets()
hosting.apply_public_defaults()


@st.cache_resource(show_spinner="Building the demo database (first start only)...")
def _database() -> None:
    hosting.ensure_database()


_database()

VIEWS = ROOT / "app" / "views"
st.navigation(
    [
        st.Page(VIEWS / "ask_page.py", title="Ask the agent", icon="💬", default=True),
        st.Page(VIEWS / "dashboard.py", title="Eval results", icon="📊"),
    ]
).run()
