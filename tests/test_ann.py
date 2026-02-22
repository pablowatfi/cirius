from __future__ import annotations

import numpy as np

from registry_service.ann_index import ANNConfig, HNSWIndex


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def test_ann_top_k_retrieval() -> None:
    config = ANNConfig(dim=64, m=16, ef_construction=100, ef_search=50)
    index = HNSWIndex(config)

    rng = np.random.default_rng(7)
    query = _norm(rng.standard_normal(64).astype(np.float32))
    close = _norm(query + 0.01 * rng.standard_normal(64).astype(np.float32))
    far = _norm(-query)

    idx_close = index.add(close)
    index.add(far)
    index.add(_norm(rng.standard_normal(64).astype(np.float32)))

    top = index.top_k(query, 2)
    assert idx_close in top
