from __future__ import annotations

from typing import Literal

from agent_app.models import AgentProfile

LLMResult = Literal["true", "false", "unknown"]


class LocalLLMAdapter:
    _ALLOWED = {"true", "false", "unknown"}

    def evaluate(self, profile: AgentProfile, category: str, question: str) -> LLMResult:
        raw = self._deterministic_rule_eval(profile=profile, category=category, question=question)
        return self._validate_or_unknown(raw)

    def _validate_or_unknown(self, raw: str) -> LLMResult:
        normalized = raw.strip().lower()
        if normalized in self._ALLOWED:
            return normalized  # type: ignore[return-value]
        return "unknown"

    def _deterministic_rule_eval(self, profile: AgentProfile, category: str, question: str) -> str:
        q = question.lower()

        if category == "activity":
            if "activit" in q or any(h.lower() in q for h in profile.hobbies):
                return "true"
            return "unknown"

        if category == "skill_level":
            if "skill" in q or profile.skill_level_kitesurf.lower() in q:
                return "true"
            return "unknown"

        if category == "location_travel":
            if "travel" in q or "location" in q:
                return "true"
            has_city = profile.city.lower() in q
            has_pref = profile.travel_preference.lower() in q
            if has_city or has_pref:
                return "true"
            return "unknown"

        if category == "lifestyle":
            if "lifestyle" in q or any(tag.lower() in q for tag in profile.lifestyle_tags):
                return "true"
            return "unknown"

        if category == "personality":
            return "unknown"

        return "unknown"
