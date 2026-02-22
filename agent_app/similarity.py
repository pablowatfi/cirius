from __future__ import annotations

from typing import Literal

import numpy as np

from agent_app.config import CONFIG

SimilarityBucket = Literal["low", "medium", "high"]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a_norm = vec_a / np.linalg.norm(vec_a)
    b_norm = vec_b / np.linalg.norm(vec_b)
    return float(np.dot(a_norm, b_norm))


def bucket_for_similarity(value: float) -> SimilarityBucket:
    if value >= CONFIG.similarity_high_threshold:
        return "high"
    if value >= CONFIG.similarity_low_threshold:
        return "medium"
    return "low"


def bucket_for_embeddings(passive_embedding: np.ndarray, active_embedding: np.ndarray) -> SimilarityBucket:
    return bucket_for_similarity(cosine_similarity(passive_embedding, active_embedding))
