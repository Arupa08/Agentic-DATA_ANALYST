"""Do the figures in a written answer come from the verified results?

The critic checks results, but a model still writes the sentence around them, and it can
miscopy a digit (the first live answer said $1,178,489.61 for a verified 1,783,489.61).
This is plain code: every figure must match a value in the evidence, allowing for rounding,
units, and simple arithmetic between results. It is lenient on purpose, because a false
alarm costs a good answer: small whole numbers and years are not checked.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from app.models.state import Plan, StepResult

MAX_DERIVED_VALUES = 60  # above this, only totals and averages of a column are derived
SMALL_INT = 10  # "top 3", "2 regions": counting words, not figures

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DATE = re.compile(
    rf"\b\d{{4}}-\d{{1,2}}(?:-\d{{1,2}})?\b|\b{_MONTH}\s\d{{1,2}}\b(?![,.]?\d)|\b\d{{1,2}}\s{_MONTH}\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(
    r"(?<![\w.])(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?P<frac>\.\d+)?"
    r"(?:\s?(?P<unit>%|(?:thousand|million|billion|bn|k|m|b)\b))?",
    re.IGNORECASE,
)
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6}
_SCALE |= {"billion": 1e9, "bn": 1e9, "b": 1e9}
# the model's typographic hyphens and narrow spaces, as plain ones
_PLAIN = str.maketrans(dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2212", "-"))
_SPACED_THOUSANDS = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))")


@dataclass(frozen=True)
class Figure:
    text: str
    value: float
    tolerance: float  # half a unit of the last digit shown


def figures(text: str) -> list[Figure]:
    """The figures in a text that are worth checking."""
    text = _DATE.sub(" ", _SPACED_THOUSANDS.sub(",", text.translate(_PLAIN)))
    found = []
    for m in _NUMBER.finditer(text):
        whole, frac = m["int"].replace(",", ""), m["frac"] or ""
        unit = (m["unit"] or "").lower()
        value = float(whole + frac)
        plain_int = not frac and not unit
        if plain_int and value <= SMALL_INT:
            continue
        if plain_int and "," not in m["int"] and 1900 <= value <= 2100:
            continue  # a year
        step = 10.0 ** -(len(frac) - 1) if frac else 1.0
        if plain_int:
            zeros = len(whole) - len(whole.rstrip("0"))
            if len(whole) - zeros >= 2:
                step = 10.0**zeros  # "1,780,000" is a rounded figure
        scale = _SCALE.get(unit, 1.0)
        found.append(Figure(m[0].strip(), value * scale, step * scale / 2))
    return found


def _numbers(value: Any) -> Iterator[float]:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        if math.isfinite(value):
            yield abs(float(value))
    elif isinstance(value, str):
        yield from _numbers_in(value)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _numbers(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _numbers(v)


def _numbers_in(text: str) -> Iterator[float]:
    for m in _NUMBER.finditer(text.translate(_PLAIN)):
        yield float(m["int"].replace(",", "") + (m["frac"] or "")) * _SCALE.get(
            (m["unit"] or "").lower(), 1.0
        )


def _columns(result: StepResult) -> list[list[float]]:
    rows: Any = result.rows
    if not rows and isinstance(result.value, dict):
        rows = result.value.get("rows")
    if not isinstance(rows, list) or not all(isinstance(r, list) for r in rows):
        return []
    return [
        [float(v) for v in column if isinstance(v, int | float) and not isinstance(v, bool)]
        for column in zip(*rows, strict=False)
    ]


def _derived(values: list[float]) -> Iterator[float]:
    for a, b in combinations(values, 2):
        yield abs(a - b)
        yield a + b
        for x, y in ((a, b), (b, a)):
            if y:
                yield abs(x / y)
                yield abs(x / y - 1)


def evidence_values(question: str, plan: Plan, results: Iterable[StepResult]) -> list[float]:
    known: list[float] = []
    measured: list[float] = []
    # the plan's SQL, not the executed one: that has the guard's own row cap in it
    for text in (question, *plan.assumptions, *(s.sql or "" for s in plan.steps)):
        known.extend(_numbers_in(text))
    for result in results:
        if not result.ok:
            continue
        known.append(float(result.row_count))
        for text in (result.llm_text, result.alt_text):
            known.extend(_numbers_in(text))
        cells = [*_numbers(result.rows), *_numbers(result.value)]
        known.extend(cells)
        measured.extend(cells)
        for column in _columns(result):
            if column:
                known.extend((abs(sum(column)), abs(sum(column) / len(column))))
    if len(measured) <= MAX_DERIVED_VALUES:
        known.extend(_derived(measured))
    return known


def unsupported_figures(text: str, evidence: list[float]) -> list[str]:
    """Figures in `text` that no evidence value explains, as written, without repeats."""

    def supported(fig: Figure) -> bool:
        slack = fig.tolerance * (1 + 1e-9) + abs(fig.value) * 1e-9
        # a ratio (0.089) is often written as a percentage (8.9%)
        return any(
            abs(v - fig.value) <= slack or abs(v * 100 - fig.value) <= slack for v in evidence
        )

    return list(dict.fromkeys(f.text for f in figures(text) if not supported(f)))
