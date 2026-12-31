"""Output guard: masks emails and key-shaped strings before text leaves the agent.

Two exits use the same rules: every answer (`redact_model` on the response) and every
LangSmith trace. The prompts already ask the model not to reveal these; this layer holds
when the model does it anyway.

Not covered: customer names. They can't be told apart from product or region names by
pattern, and the data is synthetic.
"""

from __future__ import annotations

import re
from typing import Any, TypeVar

from pydantic import BaseModel

# Lengths are bounded so a huge cell can't make the regex engine backtrack for minutes.
MASKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[\w.+-]{1,64}@[\w-]{1,63}(?:\.[\w-]{1,63})+"), "<email>"),
    # OpenAI / Anthropic, LangSmith, Tavily, Groq
    (re.compile(r"\b(?:sk|lsv2|tvly|gsk)[-_][A-Za-z0-9_-]{6,200}"), "<secret>"),
    # Google
    (re.compile(r"\bAIza[A-Za-z0-9_-]{20,200}"), "<secret>"),
)

M = TypeVar("M", bound=BaseModel)


def redact_text(text: str) -> str:
    for pattern, replacement in MASKS:
        text = pattern.sub(replacement, text)
    return text


def _walk(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, BaseModel):
        return redact_model(value)
    if isinstance(value, dict):  # keys too: python results are often {customer: total}
        out: dict[Any, Any] = {}
        for k, v in value.items():
            key = _walk(k)
            if key in out:  # two emails mask to the same text: keep both entries
                key = f"{key} #{len(out) + 1}"
            out[key] = _walk(v)
        return out
    if isinstance(value, list | tuple):
        return type(value)(_walk(v) for v in value)
    return value


def redact_model(model: M, *, keep: frozenset[str] = frozenset()) -> M:
    """A copy with every string masked, at any depth, except the fields named in `keep`."""
    update = {
        name: _walk(getattr(model, name)) for name in type(model).model_fields if name not in keep
    }
    return model.model_copy(update=update)
