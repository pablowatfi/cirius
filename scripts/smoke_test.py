from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional


@dataclass
class ServerProc:
    name: str
    proc: subprocess.Popen[str]


def _wait_for_health(url: str, timeout: float = 20.0) -> None:
    start = time.time()
    last_err: Optional[Exception] = None
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"server did not become ready: {url}; last_err={last_err}")


def _post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url} -> {detail}") from exc


def _start_server(module: str, port: int) -> ServerProc:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        module,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    return ServerProc(name=module, proc=proc)


def _stop_all(procs: list[ServerProc]) -> None:
    for item in procs:
        if item.proc.poll() is None:
            item.proc.terminate()
    for item in procs:
        if item.proc.poll() is None:
            try:
                item.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                item.proc.kill()


def main() -> None:
    registry_url = "http://127.0.0.1:9000"
    agent_a = "http://127.0.0.1:8001"
    agent_b = "http://127.0.0.1:8002"

    procs = [
        _start_server("registry_service.main:app", 9000),
        _start_server("agent_app.main:app", 8001),
        _start_server("agent_app.main:app", 8002),
    ]

    try:
        _wait_for_health(f"{registry_url}/docs")
        _wait_for_health(f"{agent_a}/docs")
        _wait_for_health(f"{agent_b}/docs")

        profile = {
            "hobbies": ["kitesurfing", "surfing"],
            "skill_level_kitesurf": "intermediate",
            "travel_preference": "weekends",
            "city": "San Diego",
            "lifestyle_tags": ["outdoors", "active"],
            "contact_email": "person@example.com",
            "contact_telegram": "@person",
            "contact_whatsapp": "+10000000000",
        }

        _post_json(f"{agent_a}/setup_profile", {"profile": profile})
        _post_json(f"{agent_b}/setup_profile", {"profile": profile})

        _post_json(
            f"{agent_a}/register_with_registry",
            {"registry_url": registry_url, "agent_url": agent_a, "domain": "social_hobby"},
        )
        _post_json(
            f"{agent_b}/register_with_registry",
            {"registry_url": registry_url, "agent_url": agent_b, "domain": "social_hobby"},
        )

        discovered = _post_json(
            f"{agent_a}/discover_candidates",
            {
                "registry_url": registry_url,
                "requester_url": agent_a,
                "domain": "social_hobby",
                "k": 50,
            },
        )
        candidates = discovered.get("candidate_urls", [])
        if agent_b not in candidates:
            raise RuntimeError(f"agent B not discovered: {candidates}")

        negotiation = _post_json(
            f"{agent_a}/negotiate/initiate",
            {
                "requester_url": agent_a,
                "peer_url": agent_b,
                "session_id": "smoke-session",
                "mandatory_categories": ["activity", "lifestyle"],
            },
        )

        if negotiation.get("status") != "accepted":
            raise RuntimeError(f"negotiation not accepted: {negotiation}")

        print("SMOKE_OK")
    finally:
        _stop_all(procs)


if __name__ == "__main__":
    main()
