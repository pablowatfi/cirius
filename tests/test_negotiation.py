from __future__ import annotations

from urllib.parse import urlparse

from fastapi.testclient import TestClient

from agent_app.main import create_app
from agent_app.models import AgentProfile
from agent_app.storage import LocalStorage


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError("http error")


class _RoutedAsyncClient:
    route_map: dict[str, TestClient] = {}

    def __init__(self, *args, **kwargs) -> None:  # noqa: ANN002, ANN003
        pass

    async def __aenter__(self) -> "_RoutedAsyncClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        return None

    async def post(self, url: str, json: dict) -> _FakeResponse:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        path = parsed.path
        client = self.route_map[base]
        resp = client.post(path, json=json)
        return _FakeResponse(resp.status_code, resp.json())


def _profile() -> dict:
    return AgentProfile(
        hobbies=["kitesurfing", "surfing"],
        skill_level_kitesurf="intermediate",
        travel_preference="weekends",
        city="San Diego",
        lifestyle_tags=["outdoors", "active"],
    ).model_dump()


def test_negotiation_category_limit_endpoint() -> None:
    storage = LocalStorage()
    app = create_app(storage)
    client = TestClient(app)

    client.post("/setup_profile", json={"profile": _profile()})
    req = {"session_id": "s1", "category": "activity", "question": "Do you like activities?", "cost": 1}

    first = client.post("/negotiate/question", json=req)
    second = client.post("/negotiate/question", json=req)

    assert first.status_code == 200
    assert first.json()["result"] in {"true", "false", "unknown"}
    assert second.status_code == 200
    assert second.json() == {"result": "unknown", "reason_code": "CATEGORY_LIMIT"}


def test_negotiation_budget_exhaustion_endpoint() -> None:
    storage = LocalStorage()
    app = create_app(storage)
    client = TestClient(app)

    client.post("/setup_profile", json={"profile": _profile()})
    resp = client.post(
        "/negotiate/question",
        json={
            "session_id": "s2",
            "category": "personality",
            "question": "personality alignment",
            "cost": 11,
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"result": "unknown", "reason_code": "BUDGET_EXHAUSTED"}


def test_end_to_end_negotiation_between_two_agents(monkeypatch) -> None:
    storage_a = LocalStorage()
    storage_b = LocalStorage()
    app_a = create_app(storage_a)
    app_b = create_app(storage_b)
    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    client_a.post("/setup_profile", json={"profile": _profile()})
    client_b.post("/setup_profile", json={"profile": _profile()})

    _RoutedAsyncClient.route_map = {
        "http://agent-a": client_a,
        "http://agent-b": client_b,
    }

    import agent_app.api as api_module

    monkeypatch.setattr(api_module.httpx, "AsyncClient", _RoutedAsyncClient)

    resp = client_a.post(
        "/negotiate/initiate",
        json={
            "requester_url": "http://agent-a",
            "peer_url": "http://agent-b",
            "session_id": "session-e2e",
            "mandatory_categories": ["activity", "lifestyle"],
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"status": "accepted"}
