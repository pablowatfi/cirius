from __future__ import annotations

from pydantic import BaseModel, Field


class RegistryConfig(BaseModel):
    protocol_version: str = "1.1"
    embed_model_version: str = "local-hash-v1"
    category_schema_version: str = "v1"
    lsh_version: str = "v1"
    lsh_bits: int = 128
    lsh_random_seed: int = 42
    embedding_dim: int = 64
    default_k: int = 50
    hamming_threshold: int = 32
    ann_m: int = 16
    ann_ef_construction: int = 200
    ann_ef_search: int = 50
    domain_default: str = "social_hobby"


CONFIG = RegistryConfig()
