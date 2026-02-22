from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse

from registry_service.config import CONFIG
from registry_service.lsh import hamming_distance, normalize_embedding
from registry_service.models import (
    DiscoverRequest,
    RegistryAgentSummary,
    RegistryAgentsResponse,
    DiscoverResponse,
    RegistrationRequest,
    RegistrationResponse,
)
from registry_service.storage import RegistryStorage, STORAGE


def build_router(storage: RegistryStorage) -> APIRouter:
    router = APIRouter()

    def _as_normalized_vector(data: list[float]) -> np.ndarray:
        vec = np.array(data, dtype=np.float32)
        if vec.shape != (CONFIG.embedding_dim,):
            raise HTTPException(status_code=400, detail="invalid embedding dimension")
        return normalize_embedding(vec)

    @router.get("/", response_class=HTMLResponse)
    def registry_dashboard() -> str:
        return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Registry Dashboard</title>
  <style>
    :root {
      --bg: #f4f7fb;
      --panel: #ffffff;
      --line: #d6dfeb;
      --ink: #122033;
      --muted: #5b6b81;
      --accent: #0a7a64;
      --accent-soft: #d8f3eb;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at 8% 0%, #dff6ff 0%, transparent 45%),
        radial-gradient(circle at 92% 100%, #ecffe2 0%, transparent 42%),
        var(--bg);
      font-family: "Avenir Next", "Segoe UI", sans-serif;
    }
    .wrap {
      max-width: 1080px;
      margin: 40px auto;
      padding: 0 18px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 12px;
      margin-bottom: 18px;
    }
    h1 {
      margin: 0;
      letter-spacing: 0.01em;
      font-size: 32px;
      font-weight: 700;
    }
    .meta {
      color: var(--muted);
      font-size: 14px;
    }
    .pill {
      display: inline-block;
      margin-left: 8px;
      padding: 4px 10px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: var(--accent);
      font-weight: 700;
      min-width: 28px;
      text-align: center;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      box-shadow: 0 14px 28px rgba(20, 40, 70, 0.05);
    }
    table {
      width: 100%;
      border-collapse: collapse;
    }
    th, td {
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid #eef2f8;
      font-size: 14px;
      vertical-align: top;
    }
    th {
      background: #f9fbff;
      color: #334865;
      font-size: 12px;
      letter-spacing: 0.02em;
      text-transform: uppercase;
    }
    tbody tr:hover {
      background: #f8fbff;
    }
    .empty {
      padding: 40px 16px;
      text-align: center;
      color: var(--muted);
      font-size: 14px;
    }
    code {
      font-family: "Menlo", "Consolas", monospace;
      background: #f6f8fb;
      border: 1px solid #e6ecf5;
      border-radius: 6px;
      padding: 2px 6px;
      word-break: break-all;
    }
    @media (max-width: 760px) {
      th, td { padding: 10px; font-size: 13px; }
      h1 { font-size: 25px; }
    }
  </style>
</head>
<body>
  <main class="wrap">
    <div class="header">
      <div>
        <h1>Registry Dashboard</h1>
        <div class="meta">Monitoring registered agents in memory<span id="count" class="pill">0</span></div>
      </div>
      <div class="meta">Auto-refresh: 2s</div>
    </div>
    <section class="card">
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Agent URL</th>
            <th>Domain</th>
            <th>Protocol</th>
            <th>LSH</th>
            <th>Embedding</th>
            <th>Category Schema</th>
          </tr>
        </thead>
        <tbody id="rows"></tbody>
      </table>
      <div id="empty" class="empty">No agents registered yet.</div>
    </section>
  </main>
  <script>
    async function loadAgents() {
      const response = await fetch('/agents');
      if (!response.ok) {
        return;
      }
      const data = await response.json();
      document.getElementById('count').textContent = String(data.count);
      const rows = document.getElementById('rows');
      rows.innerHTML = '';

      const empty = document.getElementById('empty');
      if (!data.agents.length) {
        empty.style.display = 'block';
        return;
      }
      empty.style.display = 'none';

      for (const agent of data.agents) {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td>${agent.agent_id}</td>
          <td><code>${agent.agent_url}</code></td>
          <td>${agent.domain}</td>
          <td>${agent.protocol_version}</td>
          <td>${agent.lsh_version}</td>
          <td>${agent.embed_model_version}</td>
          <td>${agent.category_schema_version}</td>
        `;
        rows.appendChild(tr);
      }
    }

    loadAgents();
    setInterval(loadAgents, 2000);
  </script>
</body>
</html>"""

    @router.post("/register", response_model=RegistrationResponse)
    def register_agent(payload: RegistrationRequest) -> RegistrationResponse:
        active = _as_normalized_vector(payload.active_embedding)
        passive = _as_normalized_vector(payload.passive_embedding)

        if payload.lsh_version != CONFIG.lsh_version:
            raise HTTPException(status_code=400, detail="unsupported lsh version")

        agent_id = storage.upsert_agent(
            agent_url=str(payload.agent_url),
            domain=payload.domain,
            active_lsh_signature=payload.active_lsh_signature,
            passive_lsh_signature=payload.passive_lsh_signature,
            active_embedding=active,
            passive_embedding=passive,
            lsh_version=payload.lsh_version,
            protocol_version=payload.protocol_version,
            embed_model_version=payload.embed_model_version,
            category_schema_version=payload.category_schema_version,
        )
        return RegistrationResponse(agent_id=agent_id)

    @router.get("/agents", response_model=RegistryAgentsResponse)
    def list_agents() -> RegistryAgentsResponse:
        records = storage.list_agents()
        agents = [
            RegistryAgentSummary(
                agent_id=record.agent_id,
                agent_url=record.agent_url,
                domain=record.domain,
                lsh_version=record.lsh_version,
                protocol_version=record.protocol_version,
                embed_model_version=record.embed_model_version,
                category_schema_version=record.category_schema_version,
            )
            for record in records
        ]
        return RegistryAgentsResponse(count=len(agents), agents=agents)

    @router.post("/discover", response_model=DiscoverResponse)
    def discover_agents(payload: DiscoverRequest) -> DiscoverResponse:
        query_embedding = _as_normalized_vector(payload.passive_embedding)
        ann_labels = storage.index.top_k(query_embedding, payload.k)
        candidates = storage.get_by_ann_labels(ann_labels)

        filtered_urls: list[str] = []
        requester_url = str(payload.requester_url)
        for candidate in candidates:
            if candidate.agent_url == requester_url:
                continue
            if candidate.domain != payload.domain:
                continue
            if hamming_distance(payload.passive_lsh_signature, candidate.active_lsh_signature) <= CONFIG.hamming_threshold:
                filtered_urls.append(candidate.agent_url)

        return DiscoverResponse(candidate_urls=filtered_urls)

    return router


router = build_router(STORAGE)
