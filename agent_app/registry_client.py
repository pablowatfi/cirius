from __future__ import annotations

from typing import Any

import httpx

from agent_app.config import CONFIG


class RegistryClient:
    async def register(
        self,
        registry_url: str,
        payload: dict[str, Any],
    ) -> int:
        async with httpx.AsyncClient(timeout=10.0) as client:
            base = registry_url.rstrip("/")
            resp = await client.post(f"{base}/register", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return int(data["agent_id"])

    async def discover(
        self,
        registry_url: str,
        requester_url: str,
        domain: str,
        passive_embedding: list[float],
        passive_lsh_signature: str,
        k: int,
    ) -> list[str]:
        req = {
            "requester_url": requester_url,
            "domain": domain,
            "passive_embedding": passive_embedding,
            "passive_lsh_signature": passive_lsh_signature,
            "k": k,
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            base = registry_url.rstrip("/")
            resp = await client.post(f"{base}/discover", json=req)
            resp.raise_for_status()
            data = resp.json()
            urls = data.get("candidate_urls", [])
            return [str(u) for u in urls]


def build_registration_payload(
    agent_url: str,
    domain: str,
    active_signature: str,
    passive_signature: str,
    active_embedding: list[float],
    passive_embedding: list[float],
) -> dict[str, Any]:
    return {
        "agent_url": agent_url,
        "domain": domain,
        "active_lsh_signature": active_signature,
        "passive_lsh_signature": passive_signature,
        "lsh_version": CONFIG.lsh_version,
        "protocol_version": CONFIG.protocol_version,
        "embed_model_version": CONFIG.embed_model_version,
        "category_schema_version": CONFIG.category_schema_version,
        "active_embedding": active_embedding,
        "passive_embedding": passive_embedding,
    }
