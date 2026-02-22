from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, HttpUrl


BoolUnknown = Literal["true", "false", "unknown"]
SimilarityBucket = Literal["low", "medium", "high"]


class AgentProfile(BaseModel):
    description: Optional[str] = None
    desired_characteristics: Optional[str] = None
    hobbies: list[str]
    skill_level_kitesurf: str
    travel_preference: str
    city: str
    lifestyle_tags: list[str]
    contact_email: Optional[str] = None
    contact_telegram: Optional[str] = None
    contact_whatsapp: Optional[str] = None


class SetupProfileRequest(BaseModel):
    profile: AgentProfile


class SetupProfileResponse(BaseModel):
    status: Literal["ok"] = "ok"


class RegisterRequest(BaseModel):
    registry_url: HttpUrl
    agent_url: HttpUrl
    domain: str


class RegisterResponse(BaseModel):
    status: Literal["ok"] = "ok"
    agent_id: int


class DiscoverRequest(BaseModel):
    registry_url: HttpUrl
    requester_url: HttpUrl
    domain: str
    k: int = Field(default=50, ge=1, le=500)


class DiscoverResponse(BaseModel):
    candidate_urls: list[HttpUrl]


class SimilarityProbeRequest(BaseModel):
    passive_embedding: list[float]


class SimilarityProbeResponse(BaseModel):
    similarity_bucket: SimilarityBucket


class NegotiationQuestionRequest(BaseModel):
    session_id: str
    category: str
    question: str
    cost: int = Field(ge=1)


class NegotiationQuestionResponse(BaseModel):
    result: BoolUnknown
    reason_code: str


class InitiateNegotiationRequest(BaseModel):
    requester_url: HttpUrl
    peer_url: HttpUrl
    session_id: str
    mandatory_categories: list[str]


class InitiateNegotiationResponse(BaseModel):
    status: Literal["accepted", "rejected"]


class BilateralProbeRequest(BaseModel):
    requester_url: HttpUrl
    requester_passive_embedding: list[float]


class BilateralProbeResponse(BaseModel):
    status: Literal["accepted", "rejected"]


class ContactExchangeResponse(BaseModel):
    email: Optional[str]
    telegram: Optional[str]
    whatsapp: Optional[str]


class AgentStateResponse(BaseModel):
    has_profile: bool
    active_lsh_signature: Optional[str]
    passive_lsh_signature: Optional[str]
