"""What a chart step asks for. Rendering lives in `app.services.tools.chart_tool`."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# one per color in the chart tool's palette (checked by its tests)
MAX_SERIES = 8


class ChartSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["bar", "line", "scatter"]
    x: str
    y: list[str] = Field(min_length=1, max_length=MAX_SERIES)
    title: str = Field(min_length=1, max_length=120)
    x_label: str | None = Field(default=None, max_length=60)
    y_label: str | None = Field(default=None, max_length=60)
    horizontal: bool = False  # bar only: better for long category names
