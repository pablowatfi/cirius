from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(embedding))
    if norm == 0.0:
        raise ValueError("embedding norm must be > 0")
    return embedding / norm


def _seed_for_plane(base_seed: int, plane_index: int) -> int:
    payload = f"{base_seed}:{plane_index}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big", signed=False) % (2**32)


def deterministic_hyperplanes(bits: int, dim: int, seed: int) -> np.ndarray:
    planes = np.zeros((bits, dim), dtype=np.float32)
    for i in range(bits):
        plane_rng = np.random.default_rng(_seed_for_plane(seed, i))
        vector = plane_rng.standard_normal(dim).astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise RuntimeError("generated zero hyperplane")
        planes[i] = vector / norm
    return planes


def signature_from_embedding(embedding: np.ndarray, hyperplanes: np.ndarray) -> str:
    emb = normalize_embedding(embedding)
    dots = hyperplanes @ emb
    bits = (dots >= 0).astype(np.uint8)
    return "".join("1" if bit else "0" for bit in bits)


def hamming_distance(sig_a: str, sig_b: str) -> int:
    if len(sig_a) != len(sig_b):
        raise ValueError("signature lengths differ")
    return sum(a != b for a, b in zip(sig_a, sig_b))


def signatures_within_hamming(
    source_signature: str,
    candidate_signatures: Iterable[str],
    threshold: int,
) -> list[int]:
    idxs: list[int] = []
    for idx, sig in enumerate(candidate_signatures):
        if hamming_distance(source_signature, sig) <= threshold:
            idxs.append(idx)
    return idxs
