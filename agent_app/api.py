from __future__ import annotations

import numpy as np
from typing import Optional
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse
import httpx

from agent_app.config import CONFIG
from agent_app.embedding import build_active_embedding, build_passive_embedding
from agent_app.llm_adapter import LocalLLMAdapter
from agent_app.lsh import deterministic_hyperplanes, signature_from_embedding
from agent_app.models import (
    AgentStateResponse,
    BilateralProbeRequest,
    BilateralProbeResponse,
    ContactExchangeResponse,
    DiscoverRequest,
    DiscoverResponse,
    InitiateNegotiationRequest,
    InitiateNegotiationResponse,
    NegotiationQuestionRequest,
    NegotiationQuestionResponse,
    RegisterRequest,
    RegisterResponse,
    SetupProfileRequest,
    SetupProfileResponse,
    SimilarityProbeRequest,
    SimilarityProbeResponse,
)
from agent_app.negotiation import handle_negotiation_question
from agent_app.registry_client import RegistryClient, build_registration_payload
from agent_app.similarity import bucket_for_embeddings
from agent_app.storage import LocalStorage, STORAGE


def build_router(storage: LocalStorage, llm: Optional[LocalLLMAdapter] = None) -> APIRouter:
    router = APIRouter()
    registry_client = RegistryClient()
    llm_adapter = llm or LocalLLMAdapter()
    hyperplanes = deterministic_hyperplanes(CONFIG.lsh_bits, CONFIG.embedding_dim, CONFIG.lsh_random_seed)

    def _vector_from_list(values: list[float]) -> np.ndarray:
        vec = np.array(values, dtype=np.float32)
        if vec.shape != (CONFIG.embedding_dim,):
            raise HTTPException(status_code=400, detail="invalid embedding dimension")
        return vec

    def _ensure_profile_setup() -> None:
        if storage.agent_state.profile is None:
            raise HTTPException(status_code=400, detail="profile not set")

    @router.get("/", response_class=HTMLResponse)
    def ui_index() -> str:
        return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent Profile Setup</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; background: #f6f8fb; color: #1c2330; }
    .wrap { max-width: 760px; margin: 40px auto; background: #fff; border: 1px solid #d9e2ef; border-radius: 12px; padding: 24px; }
    h1 { margin: 0 0 14px; font-size: 24px; }
    p { margin: 0 0 20px; color: #53627a; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .full { grid-column: 1 / -1; }
    label { display: block; font-size: 13px; margin-bottom: 6px; color: #37465d; }
    input, textarea { width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #c8d3e2; border-radius: 8px; font-size: 14px; }
    textarea { min-height: 90px; resize: vertical; }
    button { margin-top: 16px; padding: 10px 14px; border: 0; border-radius: 8px; background: #0b6bcb; color: #fff; font-weight: 600; cursor: pointer; }
    #result { margin-top: 14px; font-size: 14px; white-space: pre-wrap; }
    @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Local Agent Profile</h1>
    <p>Set who you are (description) and what you seek (desired characteristics).</p>
    <form id="profile-form" class="grid">
      <div class="full">
        <label for="description">Description (used for active profile)</label>
        <textarea id="description" placeholder="Describe yourself..."></textarea>
      </div>
      <div class="full">
        <label for="desired_characteristics">Desired Characteristics (used for passive profile)</label>
        <textarea id="desired_characteristics" placeholder="Describe what you are looking for..."></textarea>
      </div>
      <div>
        <label for="hobbies">Hobbies (comma-separated)</label>
        <input id="hobbies" placeholder="kitesurfing,surfing" />
      </div>
      <div>
        <label for="lifestyle_tags">Lifestyle Tags (comma-separated)</label>
        <input id="lifestyle_tags" placeholder="outdoors,active" />
      </div>
      <div>
        <label for="skill_level_kitesurf">Skill Level</label>
        <input id="skill_level_kitesurf" placeholder="intermediate" />
      </div>
      <div>
        <label for="travel_preference">Travel Preference</label>
        <input id="travel_preference" placeholder="weekends" />
      </div>
      <div>
        <label for="city">City</label>
        <input id="city" placeholder="San Diego" />
      </div>
      <div>
        <label for="contact_email">Contact Email</label>
        <input id="contact_email" placeholder="me@example.com" />
      </div>
      <div>
        <label for="contact_telegram">Telegram</label>
        <input id="contact_telegram" placeholder="@myhandle" />
      </div>
      <div>
        <label for="contact_whatsapp">WhatsApp</label>
        <input id="contact_whatsapp" placeholder="+10000000000" />
      </div>
      <div class="full">
        <button type="submit">Save Profile</button>
      </div>
    </form>
    <div id="result"></div>
  </div>
  <script>
    const splitCsv = (v) => v.split(',').map(x => x.trim()).filter(Boolean);
    document.getElementById('profile-form').addEventListener('submit', async (ev) => {
      ev.preventDefault();
      const payload = {
        profile: {
          description: document.getElementById('description').value || null,
          desired_characteristics: document.getElementById('desired_characteristics').value || null,
          hobbies: splitCsv(document.getElementById('hobbies').value),
          skill_level_kitesurf: document.getElementById('skill_level_kitesurf').value,
          travel_preference: document.getElementById('travel_preference').value,
          city: document.getElementById('city').value,
          lifestyle_tags: splitCsv(document.getElementById('lifestyle_tags').value),
          contact_email: document.getElementById('contact_email').value || null,
          contact_telegram: document.getElementById('contact_telegram').value || null,
          contact_whatsapp: document.getElementById('contact_whatsapp').value || null
        }
      };
      const res = await fetch('/setup_profile', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload)
      });
      const body = await res.json();
      document.getElementById('result').textContent = JSON.stringify(body, null, 2);
    });
  </script>
</body>
</html>"""

    @router.post("/setup_profile", response_model=SetupProfileResponse)
    def setup_profile(payload: SetupProfileRequest) -> SetupProfileResponse:
        profile = payload.profile
        active_embedding = build_active_embedding(profile)
        passive_embedding = build_passive_embedding(profile)
        active_signature = signature_from_embedding(active_embedding, hyperplanes)
        passive_signature = signature_from_embedding(passive_embedding, hyperplanes)

        storage.agent_state.profile = profile
        storage.agent_state.active_embedding = active_embedding
        storage.agent_state.passive_embedding = passive_embedding
        storage.agent_state.active_lsh_signature = active_signature
        storage.agent_state.passive_lsh_signature = passive_signature

        return SetupProfileResponse()

    @router.get("/state", response_model=AgentStateResponse)
    def state() -> AgentStateResponse:
        return AgentStateResponse(
            has_profile=storage.agent_state.profile is not None,
            active_lsh_signature=storage.agent_state.active_lsh_signature,
            passive_lsh_signature=storage.agent_state.passive_lsh_signature,
        )

    @router.post("/register_with_registry", response_model=RegisterResponse)
    async def register_with_registry(payload: RegisterRequest) -> RegisterResponse:
        _ensure_profile_setup()
        active_embedding = storage.agent_state.active_embedding
        passive_embedding = storage.agent_state.passive_embedding
        active_signature = storage.agent_state.active_lsh_signature
        passive_signature = storage.agent_state.passive_lsh_signature
        if active_embedding is None or passive_embedding is None or active_signature is None or passive_signature is None:
            raise HTTPException(status_code=400, detail="agent state incomplete")

        registration_payload = build_registration_payload(
            agent_url=str(payload.agent_url),
            domain=payload.domain,
            active_signature=active_signature,
            passive_signature=passive_signature,
            active_embedding=active_embedding.astype(np.float32).tolist(),
            passive_embedding=passive_embedding.astype(np.float32).tolist(),
        )
        agent_id = await registry_client.register(str(payload.registry_url), registration_payload)
        return RegisterResponse(agent_id=agent_id)

    @router.post("/discover_candidates", response_model=DiscoverResponse)
    async def discover_candidates(payload: DiscoverRequest) -> DiscoverResponse:
        _ensure_profile_setup()
        passive_embedding = storage.agent_state.passive_embedding
        passive_sig = storage.agent_state.passive_lsh_signature
        if passive_embedding is None or passive_sig is None:
            raise HTTPException(status_code=400, detail="agent state incomplete")

        urls = await registry_client.discover(
            registry_url=str(payload.registry_url),
            requester_url=str(payload.requester_url),
            domain=payload.domain,
            passive_embedding=passive_embedding.astype(np.float32).tolist(),
            passive_lsh_signature=passive_sig,
            k=payload.k,
        )
        return DiscoverResponse(candidate_urls=urls)

    @router.post("/similarity_probe", response_model=SimilarityProbeResponse)
    def similarity_probe(payload: SimilarityProbeRequest) -> SimilarityProbeResponse:
        _ensure_profile_setup()
        active_embedding = storage.agent_state.active_embedding
        if active_embedding is None:
            raise HTTPException(status_code=400, detail="agent state incomplete")

        incoming = _vector_from_list(payload.passive_embedding)
        bucket = bucket_for_embeddings(incoming, active_embedding)
        return SimilarityProbeResponse(similarity_bucket=bucket)

    @router.post("/negotiate/question", response_model=NegotiationQuestionResponse)
    def negotiate_question(payload: NegotiationQuestionRequest) -> NegotiationQuestionResponse:
        _ensure_profile_setup()
        return handle_negotiation_question(
            storage=storage,
            llm=llm_adapter,
            session_id=payload.session_id,
            category=payload.category,
            question=payload.question,
            cost=payload.cost,
        )

    @router.post("/negotiate/bilateral_probe", response_model=BilateralProbeResponse)
    async def bilateral_probe(payload: BilateralProbeRequest) -> BilateralProbeResponse:
        _ensure_profile_setup()
        own_passive = storage.agent_state.passive_embedding
        own_active = storage.agent_state.active_embedding
        if own_passive is None or own_active is None:
            raise HTTPException(status_code=400, detail="agent state incomplete")

        requester_passive = _vector_from_list(payload.requester_passive_embedding)
        local_bucket = bucket_for_embeddings(requester_passive, own_active)

        async with httpx.AsyncClient(timeout=10.0) as client:
            requester_base = str(payload.requester_url).rstrip("/")
            resp = await client.post(
                f"{requester_base}/similarity_probe",
                json={"passive_embedding": own_passive.astype(np.float32).tolist()},
            )
            resp.raise_for_status()
            remote_bucket = resp.json().get("similarity_bucket", "low")

        accepted = local_bucket == "high" and remote_bucket == "high"
        return BilateralProbeResponse(status="accepted" if accepted else "rejected")

    def _question_for_category(category: str) -> tuple[str, int]:
        if category == "activity":
            return ("Do you enjoy the same activities?", 1)
        if category == "skill_level":
            return ("Is your skill level compatible?", 1)
        if category == "location_travel":
            return ("Can location and travel needs align?", 1)
        if category == "lifestyle":
            return ("Do lifestyle preferences align?", 1)
        if category == "personality":
            return ("personality alignment", 2)
        return ("generic compatibility", 2)

    @router.post("/negotiate/initiate", response_model=InitiateNegotiationResponse)
    async def initiate_negotiation(payload: InitiateNegotiationRequest) -> InitiateNegotiationResponse:
        _ensure_profile_setup()
        own_passive = storage.agent_state.passive_embedding
        if own_passive is None:
            raise HTTPException(status_code=400, detail="agent state incomplete")

        async with httpx.AsyncClient(timeout=10.0) as client:
            peer_base = str(payload.peer_url).rstrip("/")
            bilateral_resp = await client.post(
                f"{peer_base}/negotiate/bilateral_probe",
                json={
                    "requester_url": str(payload.requester_url),
                    "requester_passive_embedding": own_passive.astype(np.float32).tolist(),
                },
            )
            if bilateral_resp.status_code >= 400:
                return InitiateNegotiationResponse(status="rejected")
            if bilateral_resp.json().get("status") != "accepted":
                return InitiateNegotiationResponse(status="rejected")

            for category in payload.mandatory_categories:
                question, cost = _question_for_category(category)
                q_resp = await client.post(
                    f"{peer_base}/negotiate/question",
                    json={
                        "session_id": payload.session_id,
                        "category": category,
                        "question": question,
                        "cost": cost,
                    },
                )
                if q_resp.status_code >= 400:
                    return InitiateNegotiationResponse(status="rejected")
                body = q_resp.json()
                if body.get("result") != "true":
                    return InitiateNegotiationResponse(status="rejected")

        return InitiateNegotiationResponse(status="accepted")

    @router.get("/contact", response_model=ContactExchangeResponse)
    def contact() -> ContactExchangeResponse:
        _ensure_profile_setup()
        profile = storage.agent_state.profile
        if profile is None:
            raise HTTPException(status_code=400, detail="profile not set")
        return ContactExchangeResponse(
            email=profile.contact_email,
            telegram=profile.contact_telegram,
            whatsapp=profile.contact_whatsapp,
        )

    return router


router = build_router(STORAGE)
