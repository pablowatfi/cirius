from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ANNConfig:
    dim: int
    m: int
    ef_construction: int
    ef_search: int


class HNSWIndex:
    def __init__(self, config: ANNConfig) -> None:
        self._config = config
        self._id_to_vector: dict[int, np.ndarray] = {}
        self._next_id = 0
        self._backend: str
        self._hnsw = None
        self._annoy = None
        self._annoy_built = False
        self._init_backend()

    def _init_backend(self) -> None:
        try:
            import hnswlib  # type: ignore

            self._backend = "hnsw"
            self._hnsw = hnswlib.Index(space="cosine", dim=self._config.dim)
            self._hnsw.init_index(max_elements=10000, ef_construction=self._config.ef_construction, M=self._config.m)
            self._hnsw.set_ef(self._config.ef_search)
            return
        except ImportError:
            pass

        try:
            from annoy import AnnoyIndex  # type: ignore

            self._backend = "annoy"
            self._annoy = AnnoyIndex(self._config.dim, "angular")
            return
        except ImportError as exc:
            raise RuntimeError("hnswlib or annoy is required for ANN") from exc

    def _ensure_capacity(self, minimum: int) -> None:
        if self._hnsw is None:
            return
        current_capacity = self._hnsw.get_max_elements()
        if minimum <= current_capacity:
            return
        new_capacity = max(minimum, current_capacity * 2)
        self._hnsw.resize_index(new_capacity)

    def add(self, vector: np.ndarray) -> int:
        label = self._next_id
        self._next_id += 1
        vec = vector.astype(np.float32)

        if self._backend == "hnsw":
            if self._hnsw is None:
                raise RuntimeError("hnsw backend not initialized")
            self._ensure_capacity(self._next_id)
            self._hnsw.add_items(vec.reshape(1, -1), np.array([label], dtype=np.int64))
        else:
            if self._annoy is None:
                raise RuntimeError("annoy backend not initialized")
            self._annoy.add_item(label, vec.tolist())
            self._annoy_built = False

        self._id_to_vector[label] = vec
        return label

    def top_k(self, query: np.ndarray, k: int) -> list[int]:
        if not self._id_to_vector:
            return []

        k_eff = min(k, len(self._id_to_vector))
        vec = query.astype(np.float32)

        if self._backend == "hnsw":
            if self._hnsw is None:
                raise RuntimeError("hnsw backend not initialized")
            labels, _ = self._hnsw.knn_query(vec.reshape(1, -1), k=k_eff)
            return [int(x) for x in labels[0].tolist()]

        if self._annoy is None:
            raise RuntimeError("annoy backend not initialized")
        if not self._annoy_built:
            self._annoy.build(10)
            self._annoy_built = True
        return [int(x) for x in self._annoy.get_nns_by_vector(vec.tolist(), k_eff)]
