from __future__ import annotations

from pydantic import BaseModel


class AgentConfig(BaseModel):
    protocol_version: str = "1.1"
    embed_model_version: str = "local-hash-v1"
    category_schema_version: str = "v1"
    lsh_version: str = "v1"
    lsh_bits: int = 128
    lsh_random_seed: int = 42
    embedding_dim: int = 64
    domain_default: str = "social_hobby"
    privacy_budget_total: int = 10
    categories: tuple[str, ...] = (
        "activity",
        "skill_level",
        "location_travel",
        "lifestyle",
        "personality",
    )
    similarity_low_threshold: float = 0.40
    similarity_high_threshold: float = 0.75


CONFIG = AgentConfig()
