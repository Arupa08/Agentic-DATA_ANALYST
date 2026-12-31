"""A knowledge note the retriever can hand to the planner and critic."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class KnowledgeNote(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str  # "<file>#<heading-slug>"
    title: str
    text: str


class Source(BaseModel):
    """What the response cites: attached by code, never written by a model."""

    id: str
    title: str
