from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class RegistrationRequest(BaseModel):
    agent_url: HttpUrl
    domain: str = Field(min_length=1)
    active_lsh_signature: str = Field(min_length=128, max_length=128)
    passive_lsh_signature: str = Field(min_length=128, max_length=128)
    lsh_version: str
    protocol_version: str
    embed_model_version: str
    category_schema_version: str
    active_embedding: list[float]
    passive_embedding: list[float]


class RegistrationResponse(BaseModel):
    status: Literal["ok"] = "ok"
    agent_id: int


class DiscoverRequest(BaseModel):
    requester_url: HttpUrl
    domain: str
    passive_embedding: list[float]
    passive_lsh_signature: str = Field(min_length=128, max_length=128)
    k: int = Field(default=50, ge=1, le=500)


class DiscoverResponse(BaseModel):
    candidate_urls: list[HttpUrl]


class RegistryAgentSummary(BaseModel):
    agent_id: int
    agent_url: HttpUrl
    domain: str
    lsh_version: str
    protocol_version: str
    embed_model_version: str
    category_schema_version: str


class RegistryAgentsResponse(BaseModel):
    count: int
    agents: list[RegistryAgentSummary]
