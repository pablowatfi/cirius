from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from agent_app.main import create_app
from agent_app.models import AgentProfile
from agent_app.similarity import bucket_for_similarity
from agent_app.storage import LocalStorage


def test_similarity_bucket_mapping() -> None:
    assert bucket_for_similarity(0.2) == "low"
    assert bucket_for_similarity(0.5) == "medium"
    assert bucket_for_similarity(0.9) == "high"


def test_similarity_probe_endpoint_returns_bucket_only() -> None:
    storage = LocalStorage()
    app = create_app(storage)
    client = TestClient(app)

    profile = AgentProfile(
        hobbies=["kitesurfing"],
        skill_level_kitesurf="intermediate",
        travel_preference="weekends",
        city="San Diego",
        lifestyle_tags=["outdoors"],
    )
    setup = client.post("/setup_profile", json={"profile": profile.model_dump()})
    assert setup.status_code == 200

    vec = np.ones(64, dtype=np.float32)
    vec = (vec / np.linalg.norm(vec)).tolist()
    probe = client.post("/similarity_probe", json={"passive_embedding": vec})
    assert probe.status_code == 200
    body = probe.json()
    assert set(body.keys()) == {"similarity_bucket"}
    assert body["similarity_bucket"] in {"low", "medium", "high"}
