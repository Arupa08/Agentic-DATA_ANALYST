"""Load the knowledge notes: every `## heading` in knowledge/*.md is one note.

The notes ship with the code and change by review. Nothing adds to them at run time, so
the app can't be used to poison them.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from app.models.knowledge import KnowledgeNote

KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"
_HEADING = re.compile(r"^## +(.+?)\s*$", re.MULTILINE)


class KnowledgeError(RuntimeError):
    """The notes are missing or malformed. Raised at startup, not mid-question."""


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def parse_notes(name: str, markdown: str) -> list[KnowledgeNote]:
    parts = _HEADING.split(markdown)  # [preamble, title, body, title, body, ...]
    notes = []
    for title, body in zip(parts[1::2], parts[2::2], strict=True):
        if not body.strip():
            raise KnowledgeError(f"{name}: note {title!r} is empty")
        notes.append(KnowledgeNote(id=f"{name}#{_slug(title)}", title=title, text=body.strip()))
    return notes


def read_notes(directory: Path) -> tuple[KnowledgeNote, ...]:
    notes = [
        note
        for path in sorted(directory.glob("*.md"))
        for note in parse_notes(path.stem, path.read_text(encoding="utf-8"))
    ]
    if not notes:
        raise KnowledgeError("no knowledge notes found")
    ids = [n.id for n in notes]
    if dupes := sorted({i for i in ids if ids.count(i) > 1}):
        raise KnowledgeError(f"duplicate note ids: {dupes}")
    return tuple(notes)


@cache
def load_notes() -> tuple[KnowledgeNote, ...]:
    return read_notes(KNOWLEDGE_DIR)
