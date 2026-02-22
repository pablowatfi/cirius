from __future__ import annotations

from dataclasses import dataclass

from agent_app.config import CONFIG
from agent_app.llm_adapter import LocalLLMAdapter
from agent_app.models import NegotiationQuestionResponse
from agent_app.policy import enforce_category_and_budget
from agent_app.storage import LocalStorage


@dataclass
class QuestionType:
    name: str
    min_cost: int


def classify_question(question: str) -> QuestionType:
    q = question.strip().lower()
    structured_prefixes = (
        "is ",
        "are ",
        "do ",
        "does ",
        "can ",
        "will ",
        "has ",
        "have ",
    )
    if q.startswith(structured_prefixes) and q.endswith("?"):
        return QuestionType(name="structured", min_cost=1)
    return QuestionType(name="semantic", min_cost=2)


def handle_negotiation_question(
    storage: LocalStorage,
    llm: LocalLLMAdapter,
    session_id: str,
    category: str,
    question: str,
    cost: int,
) -> NegotiationQuestionResponse:
    session = storage.get_or_create_session(session_id=session_id, budget=CONFIG.privacy_budget_total)

    q_type = classify_question(question)
    if cost < q_type.min_cost:
        return NegotiationQuestionResponse(result="unknown", reason_code="INVALID_COST")

    decision = enforce_category_and_budget(session, category, cost)
    if not decision.allowed:
        return NegotiationQuestionResponse(result="unknown", reason_code=decision.reason_code)

    profile = storage.agent_state.profile
    if profile is None:
        return NegotiationQuestionResponse(result="unknown", reason_code="PROFILE_NOT_SET")

    result = llm.evaluate(profile=profile, category=category, question=question)
    if result == "unknown":
        return NegotiationQuestionResponse(result="unknown", reason_code="LLM_UNKNOWN")
    return NegotiationQuestionResponse(result=result, reason_code="OK")
