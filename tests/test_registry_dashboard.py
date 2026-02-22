from __future__ import annotations

from fastapi.testclient import TestClient

from registry_service.config import CONFIG
from registry_service.main import create_app
from registry_service.storage import RegistryStorage


def _embedding() -> list[float]:
    return [1.0] * CONFIG.embedding_dim


def _signature() -> str:
    return "0" * CONFIG.lsh_bits


def _registration_payload(agent_url: str) -> dict:
    return {
        "agent_url": agent_url,
        "domain": CONFIG.domain_default,
        "active_lsh_signature": _signature(),
        "passive_lsh_signature": _signature(),
        "lsh_version": CONFIG.lsh_version,
        "protocol_version": CONFIG.protocol_version,
        "embed_model_version": CONFIG.embed_model_version,
        "category_schema_version": CONFIG.category_schema_version,
        "active_embedding": _embedding(),
        "passive_embedding": _embedding(),
    }


def test_registry_dashboard_page_renders() -> None:
    app = create_app(RegistryStorage())
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "Registry Dashboard" in resp.text


def test_registry_agents_endpoint_lists_registered_agents() -> None:
    app = create_app(RegistryStorage())
    client = TestClient(app)

    register = client.post("/register", json=_registration_payload("http://agent-a.test"))
    assert register.status_code == 200

    agents = client.get("/agents")
    assert agents.status_code == 200
    body = agents.json()
    assert body["count"] == 1
    assert len(body["agents"]) == 1
    assert body["agents"][0]["agent_url"] == "http://agent-a.test/"
