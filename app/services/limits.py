"""An in-memory daily allowance: dollars for the API, questions for the public demo.

Kept per process, so it resets on restart. A provider-side cap is still required.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections.abc import Callable


def _utc_today() -> dt.date:
    return dt.datetime.now(dt.UTC).date()


class DailyAllowance:
    def __init__(self, limit: float, today: Callable[[], dt.date] = _utc_today) -> None:
        self.limit = limit
        self._today = today
        self._lock = threading.Lock()
        self._day = today()
        self._used = 0.0

    def _roll_over(self) -> None:
        if (day := self._today()) != self._day:
            self._day, self._used = day, 0.0

    def exhausted(self) -> bool:
        with self._lock:
            self._roll_over()
            return self._used >= self.limit

    def add(self, amount: float) -> None:
        with self._lock:
            self._roll_over()
            self._used += amount

    def take(self, amount: float) -> bool:
        """Use `amount` if it still fits, in one step, so two callers can't share the last one."""
        with self._lock:
            self._roll_over()
            if self._used + amount > self.limit:
                return False
            self._used += amount
            return True
