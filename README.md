# Cirius MVP: Privacy-Preserving Social Agents Protocol

This repository contains an MVP implementation of `SOCIAL_AGENTS_PROTOCOL_SPEC.md` with two independent services:

- `registry_service`: central discovery registry with ANN + LSH filtering
- `agent_app`: local per-user agent that manages profile, similarity probe, and negotiation

## What This MVP Implements

- Independent local agent processes
- Central registry service
- ANN candidate retrieval (`hnswlib`, with Annoy fallback)
- Deterministic 128-bit LSH signatures from a fixed seed
- Bilateral similarity probe with bucket-only output (`low|medium|high`)
- Category-limited negotiation (`1 question/category/session`)
- Privacy budget enforcement (`privacy_budget_total = 10`)
- Strict constrained responses (`true|false|unknown`, no free-form peer responses)
- Versioned protocol/config fields in registration
- Pytest test suite (unit + endpoint + e2e negotiation via `TestClient`)

## Requirements

- Python 3.9+ (project target is 3.11+, but current code and tests run on 3.9 too)
- macOS/Linux shell

## Project Layout

```text
registry_service/
  main.py
  config.py
  models.py
  ann_index.py
  lsh.py
  storage.py
  api.py

agent_app/
  main.py
  config.py
  models.py
  storage.py
  embedding.py
  lsh.py
  registry_client.py
  similarity.py
  negotiation.py
  policy.py
  llm_adapter.py
  api.py

tests/
  test_lsh.py
  test_ann.py
  test_similarity_probe.py
  test_negotiation.py
  test_policy.py

scripts/
  smoke_test.py

Makefile
requirements.txt
SOCIAL_AGENTS_PROTOCOL_SPEC.md
```

## Quick Start

### 1. Install dependencies

```bash
make install
```

This creates `.venv` and installs all requirements.

### 2. Run tests

```bash
make test
```

Expected success:

```text
10 passed
```

### 3. Run automated smoke test

```bash
make smoke
```

This script starts:

- registry on `127.0.0.1:9000`
- agent A on `127.0.0.1:8001`
- agent B on `127.0.0.1:8002`

Then it executes setup → register → discover → negotiate and checks success.

Expected success:

```text
SMOKE_OK
```

## Manual Run (Three Terminals)

### Terminal 1: Registry

```bash
source .venv/bin/activate
uvicorn registry_service.main:app --port 9000
```

### Terminal 2: Agent A

```bash
source .venv/bin/activate
uvicorn agent_app.main:app --port 8001
```

### Terminal 3: Agent B

```bash
source .venv/bin/activate
uvicorn agent_app.main:app --port 8002
```

## CLI Operations (Against Running Agents)

The agent CLI is exposed in `agent_app/main.py`.

Each running agent also has a built-in UI at:

- `http://127.0.0.1:8001/`
- `http://127.0.0.1:8002/`

Use this page to set:

- `description` (active profile narrative)
- `desired_characteristics` (what the passive profile seeks)
- structured fields (hobbies, skill, travel, city, lifestyle tags, contacts)

### Setup profile interactively

Run once per agent:

```bash
source .venv/bin/activate
python -m agent_app.main setup --agent-url http://127.0.0.1:8001
python -m agent_app.main setup --agent-url http://127.0.0.1:8002
```

Or use the browser UI for each agent and submit the form.

### Register agents in registry

```bash
python -m agent_app.main register --agent-url http://127.0.0.1:8001 --registry-url http://127.0.0.1:9000 --domain social_hobby
python -m agent_app.main register --agent-url http://127.0.0.1:8002 --registry-url http://127.0.0.1:9000 --domain social_hobby
```

### Discover candidates

```bash
python -m agent_app.main discover --agent-url http://127.0.0.1:8001 --registry-url http://127.0.0.1:9000 --domain social_hobby --k 50
```

### Initiate negotiation

```bash
python -m agent_app.main negotiate \
  --agent-url http://127.0.0.1:8001 \
  --peer-url http://127.0.0.1:8002 \
  --session-id session-1 \
  --mandatory-categories activity lifestyle
```

## HTTP API Summary

### Registry API

- `POST /register`
- `POST /discover`
- `GET /agents` (list registered agents for dashboard/monitoring)

Registry dashboard:

- `http://127.0.0.1:9000/`

### Agent API

- `POST /setup_profile`
- `GET /state`
- `POST /register_with_registry`
- `POST /discover_candidates`
- `POST /similarity_probe`
- `POST /negotiate/bilateral_probe`
- `POST /negotiate/question`
- `POST /negotiate/initiate`
- `GET /contact`

Interactive docs:

- Registry: `http://127.0.0.1:9000/docs`
- Agent: `http://127.0.0.1:8001/docs`

## Test Coverage

- Deterministic LSH reproducibility
- LSH approximate behavior (near vectors lower Hamming distance)
- ANN top-K retrieval behavior
- Similarity bucket mapping and endpoint response shape
- Category-limit enforcement
- Privacy budget exhaustion behavior
- End-to-end two-agent negotiation flow via FastAPI `TestClient`

## Configuration Notes

Key defaults live in:

- `registry_service/config.py`
- `agent_app/config.py`

Important constants include:

- `LSH_BITS = 128`
- `LSH_RANDOM_SEED = 42`
- `privacy_budget_total = 10`
- similarity thresholds (`low/medium/high` bucket mapping)

## Privacy and Output Constraints

Implemented constraints include:

- Registry stores no raw profile text
- Similarity probe returns only bucket labels
- Negotiation responses constrained to `true|false|unknown`
- Question-per-category and budget limits enforced per session

## Troubleshooting

### `No module named ...`

Run:

```bash
make install
```

And ensure you use `.venv` Python.

### Type annotation errors on Python 3.9

Code has been made Python 3.9-compatible (`Optional[...]`), but ensure your venv is recreated if stale bytecode/deps exist:

```bash
rm -rf .venv
make install
make test
```

### Port already in use

Change ports in uvicorn commands or stop existing processes using `8001`, `8002`, `9000`.

### `make smoke` fails

Check that:

- dependencies installed in `.venv`
- no conflicting local servers already running
- local firewall is not blocking loopback connections

## Development Workflow

Recommended cycle:

```bash
make install
make test
make smoke
```

Then run manual API/CLI checks as needed.
