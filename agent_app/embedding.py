from __future__ import annotations

import hashlib

import numpy as np

from agent_app.config import CONFIG
from agent_app.models import AgentProfile


def _token_vector(token: str, dim: int) -> np.ndarray:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big", signed=False) % (2**32)
    rng = np.random.default_rng(seed)
    return rng.standard_normal(dim).astype(np.float32)


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("cannot normalize zero vector")
    return vec / norm


def _build_vector(tokens: list[str]) -> np.ndarray:
    if not tokens:
        tokens = ["empty"]
    vec = np.zeros(CONFIG.embedding_dim, dtype=np.float32)
    for token in tokens:
        vec += _token_vector(token, CONFIG.embedding_dim)
    return _normalize(vec)


def _tokenize_text(value: str) -> list[str]:
    normalized = value.lower().replace(",", " ").replace(".", " ")
    return [part for part in normalized.split() if part]


def build_active_embedding(profile: AgentProfile) -> np.ndarray:
    tokens: list[str] = [
        "active",
        f"skill:{profile.skill_level_kitesurf}",
        f"travel:{profile.travel_preference}",
        f"city:{profile.city}",
    ]
    tokens.extend(f"hobby:{h}" for h in sorted(profile.hobbies))
    tokens.extend(f"life:{x}" for x in sorted(profile.lifestyle_tags))
    if profile.description:
        tokens.extend(f"desc:{tok}" for tok in _tokenize_text(profile.description))
    return _build_vector(tokens)


def build_passive_embedding(profile: AgentProfile) -> np.ndarray:
    tokens: list[str] = [
        "passive",
        f"skill:{profile.skill_level_kitesurf}",
        f"travel:{profile.travel_preference}",
        f"city:{profile.city}",
    ]
    tokens.extend(f"hobby:{h}" for h in sorted(profile.hobbies))
    tokens.extend(f"life:{x}" for x in sorted(profile.lifestyle_tags))
    if profile.desired_characteristics:
        tokens.extend(f"desired:{tok}" for tok in _tokenize_text(profile.desired_characteristics))
    return _build_vector(tokens)
