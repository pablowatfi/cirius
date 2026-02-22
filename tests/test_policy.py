from __future__ import annotations

from agent_app.policy import enforce_category_and_budget
from agent_app.storage import SessionPolicyState


def test_category_enforcement() -> None:
    state = SessionPolicyState(remaining_budget=10)
    d1 = enforce_category_and_budget(state, "activity", 1)
    assert d1.allowed is True
    d2 = enforce_category_and_budget(state, "activity", 1)
    assert d2.allowed is False
    assert d2.reason_code == "CATEGORY_LIMIT"


def test_privacy_budget_exhaustion() -> None:
    state = SessionPolicyState(remaining_budget=1)
    d = enforce_category_and_budget(state, "lifestyle", 2)
    assert d.allowed is False
    assert d.reason_code == "BUDGET_EXHAUSTED"
