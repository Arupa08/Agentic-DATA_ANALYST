"""A daily spend cap across all users of the API.

The per-question cap can't stop many cheap questions from adding up. Kept in memory per
process, so it resets on restart: the provider's own monthly cap is still required.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Callable

# charged when a model has no known price, so an unpriced model can't bypass the cap
UNPRICED_QUESTION_USD = 0.25


def _utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


class DailyBudget:
    def __init__(self, limit_usd: float, today: Callable[[], dt.date] = _utc_today) -> None:
        self.limit_usd = limit_usd
        self._today = today
        self._lock = threading.Lock()
        self._day = today()
        self._spent = 0.0

    def _roll_over(self) -> None:
        if (day := self._today()) != self._day:
            self._day, self._spent = day, 0.0

    def exhausted(self) -> bool:
        with self._lock:
            self._roll_over()
            return self._spent >= self.limit_usd

    def add(self, cost_usd: float, *, unpriced: bool = False) -> None:
        """Questions already running can overshoot the cap by their own (capped) cost."""
        with self._lock:
            self._roll_over()
            self._spent += max(cost_usd, UNPRICED_QUESTION_USD) if unpriced else cost_usd
