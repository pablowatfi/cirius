from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from agent_app.models import AgentProfile


@dataclass
class SessionPolicyState:
    remaining_budget: int
    asked_categories: set[str] = field(default_factory=set)


@dataclass
class AgentState:
    profile: Optional[AgentProfile] = None
    active_embedding: Optional[np.ndarray] = None
    passive_embedding: Optional[np.ndarray] = None
    active_lsh_signature: Optional[str] = None
    passive_lsh_signature: Optional[str] = None


class LocalStorage:
    def __init__(self) -> None:
        self.agent_state = AgentState()
        self.sessions: dict[str, SessionPolicyState] = {}

    def get_or_create_session(self, session_id: str, budget: int) -> SessionPolicyState:
        existing = self.sessions.get(session_id)
        if existing is not None:
            return existing
        created = SessionPolicyState(remaining_budget=budget)
        self.sessions[session_id] = created
        return created


STORAGE = LocalStorage()
