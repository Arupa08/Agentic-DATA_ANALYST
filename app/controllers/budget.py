"""A daily spend cap across all users of the API.

The per-question cap can't stop many cheap questions from adding up. Questions already
running when the cap is reached can overshoot it by their own (capped) cost.
"""

from __future__ import annotations

from app.services.limits import DailyAllowance

# charged when a model has no known price, so an unpriced model can't bypass the cap
UNPRICED_QUESTION_USD = 0.25


class DailyBudget(DailyAllowance):
    def charge(self, cost_usd: float, *, unpriced: bool = False) -> None:
        self.add(max(cost_usd, UNPRICED_QUESTION_USD) if unpriced else cost_usd)
