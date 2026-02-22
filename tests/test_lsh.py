from __future__ import annotations

import numpy as np

from agent_app.config import CONFIG
from agent_app.lsh import deterministic_hyperplanes, hamming_distance, signature_from_embedding


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def test_lsh_reproducibility() -> None:
    planes_a = deterministic_hyperplanes(CONFIG.lsh_bits, CONFIG.embedding_dim, CONFIG.lsh_random_seed)
    planes_b = deterministic_hyperplanes(CONFIG.lsh_bits, CONFIG.embedding_dim, CONFIG.lsh_random_seed)
    assert np.allclose(planes_a, planes_b)

    rng = np.random.default_rng(0)
    v = _norm(rng.standard_normal(CONFIG.embedding_dim).astype(np.float32))
    sig_a = signature_from_embedding(v, planes_a)
    sig_b = signature_from_embedding(v, planes_b)
    assert sig_a == sig_b


def test_lsh_approximate_behavior() -> None:
    planes = deterministic_hyperplanes(CONFIG.lsh_bits, CONFIG.embedding_dim, CONFIG.lsh_random_seed)
    rng = np.random.default_rng(1)
    base = _norm(rng.standard_normal(CONFIG.embedding_dim).astype(np.float32))
    close = _norm(base + 0.05 * rng.standard_normal(CONFIG.embedding_dim).astype(np.float32))
    far = _norm(-base)

    sig_base = signature_from_embedding(base, planes)
    sig_close = signature_from_embedding(close, planes)
    sig_far = signature_from_embedding(far, planes)

    assert hamming_distance(sig_base, sig_close) < hamming_distance(sig_base, sig_far)
