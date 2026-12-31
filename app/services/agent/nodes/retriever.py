"""Retriever: picks the knowledge notes that match the question. No model call.

Runs once per question, before the planner; replans reuse the same notes.
"""

from __future__ import annotations

import logging

from app.models.state import AgentState, NodeFn
from app.services.rag.retriever import Retriever, within_budget

log = logging.getLogger(__name__)


def make_retriever(retriever: Retriever, top_k: int) -> NodeFn:
    def retrieve(state: AgentState) -> AgentState:
        notes = within_budget(retriever.search(state["question"], top_k))
        log.info("knowledge_retrieved", extra={"notes": [n.id for n in notes]})
        return {"knowledge": notes}

    return retrieve
