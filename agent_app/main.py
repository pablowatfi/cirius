from __future__ import annotations

import argparse
from typing import Optional

import httpx
from fastapi import FastAPI

from agent_app.api import build_router, router
from agent_app.config import CONFIG
from agent_app.storage import LocalStorage


def create_app(storage: Optional[LocalStorage] = None) -> FastAPI:
    application = FastAPI(title="agent_app", version="1.0.0")
    if storage is None:
        application.include_router(router)
    else:
        application.include_router(build_router(storage))
    return application


app = create_app()


def _prompt_list(label: str) -> list[str]:
    raw = input(f"{label} (comma-separated): ").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _run_setup(agent_url: str) -> None:
    profile = {
        "hobbies": _prompt_list("hobbies"),
        "skill_level_kitesurf": input("skill_level_kitesurf: ").strip(),
        "travel_preference": input("travel_preference: ").strip(),
        "city": input("city: ").strip(),
        "lifestyle_tags": _prompt_list("lifestyle_tags"),
        "contact_email": input("contact_email (optional): ").strip() or None,
        "contact_telegram": input("contact_telegram (optional): ").strip() or None,
        "contact_whatsapp": input("contact_whatsapp (optional): ").strip() or None,
    }
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(f"{agent_url}/setup_profile", json={"profile": profile})
        resp.raise_for_status()


def _run_register(agent_url: str, registry_url: str, domain: str) -> None:
    body = {"registry_url": registry_url, "agent_url": agent_url, "domain": domain}
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(f"{agent_url}/register_with_registry", json=body)
        resp.raise_for_status()


def _run_discover(agent_url: str, registry_url: str, domain: str, k: int) -> None:
    body = {"registry_url": registry_url, "requester_url": agent_url, "domain": domain, "k": k}
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(f"{agent_url}/discover_candidates", json=body)
        resp.raise_for_status()
        print(resp.json())


def _run_negotiate(agent_url: str, peer_url: str, session_id: str, mandatory_categories: list[str]) -> None:
    body = {
        "requester_url": agent_url,
        "peer_url": peer_url,
        "session_id": session_id,
        "mandatory_categories": mandatory_categories,
    }
    with httpx.Client(timeout=10.0) as client:
        resp = client.post(f"{agent_url}/negotiate/initiate", json=body)
        resp.raise_for_status()
        print(resp.json())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")

    p_setup = sub.add_parser("setup")
    p_setup.add_argument("--agent-url", required=True)

    p_register = sub.add_parser("register")
    p_register.add_argument("--agent-url", required=True)
    p_register.add_argument("--registry-url", required=True)
    p_register.add_argument("--domain", default=CONFIG.domain_default)

    p_discover = sub.add_parser("discover")
    p_discover.add_argument("--agent-url", required=True)
    p_discover.add_argument("--registry-url", required=True)
    p_discover.add_argument("--domain", default=CONFIG.domain_default)
    p_discover.add_argument("--k", type=int, default=50)

    p_negotiate = sub.add_parser("negotiate")
    p_negotiate.add_argument("--agent-url", required=True)
    p_negotiate.add_argument("--peer-url", required=True)
    p_negotiate.add_argument("--session-id", required=True)
    p_negotiate.add_argument("--mandatory-categories", nargs="+", required=True)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "setup":
        _run_setup(args.agent_url)
    elif args.command == "register":
        _run_register(args.agent_url, args.registry_url, args.domain)
    elif args.command == "discover":
        _run_discover(args.agent_url, args.registry_url, args.domain, args.k)
    elif args.command == "negotiate":
        _run_negotiate(args.agent_url, args.peer_url, args.session_id, args.mandatory_categories)


if __name__ == "__main__":
    main()
