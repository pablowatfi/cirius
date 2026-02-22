from __future__ import annotations

from dataclasses import dataclass

from agent_app.config import CONFIG
from agent_app.storage import SessionPolicyState


@dataclass
class PolicyDecision:
    allowed: bool
    reason_code: str


def enforce_category_and_budget(
    state: SessionPolicyState,
    category: str,
    cost: int,
) -> PolicyDecision:
    if category not in CONFIG.categories:
        return PolicyDecision(allowed=False, reason_code="INVALID_CATEGORY")

    if category in state.asked_categories:
        return PolicyDecision(allowed=False, reason_code="CATEGORY_LIMIT")

    if state.remaining_budget < cost:
        return PolicyDecision(allowed=False, reason_code="BUDGET_EXHAUSTED")

    state.asked_categories.add(category)
    state.remaining_budget -= cost
    return PolicyDecision(allowed=True, reason_code="OK")
