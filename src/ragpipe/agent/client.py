"""Call the ingestion agent over A2A (JSON-RPC ``message/send`` on LangGraph's Agent Server)."""

from __future__ import annotations

import json
import uuid
from typing import Any, Sequence

import httpx
import yaml

from ragpipe.config import Config

DEFAULT_URL = "http://127.0.0.1:2024"
DEFAULT_ASSISTANT = "ingestion_agent"


def build_payload(config: Config | dict, stages: Sequence[str] = ("ingest", "crawl", "chunk"),
                  resume: str | None = None) -> str:
    """YAML text the calling agent sends: the config plus ``stages`` and optional ``resume``."""
    data = config.model_dump(mode="json") if isinstance(config, Config) else dict(config)
    data["stages"] = list(stages)
    if resume is not None:
        data["resume"] = resume
    return yaml.safe_dump(data, sort_keys=False)


def _text_parts(parts: list[dict]) -> list[str]:
    return [p["text"] for p in parts or [] if "text" in p and p.get("kind", "text") == "text"]


def _reply_text(result: dict) -> str:
    result = result.get("task", result)  # A2A v1.0 wraps the task
    for artifact in result.get("artifacts") or []:
        texts = _text_parts(artifact.get("parts"))
        if texts:
            return texts[0]
    texts = _text_parts(((result.get("status") or {}).get("message") or {}).get("parts"))
    if texts:
        return texts[0]
    raise RuntimeError(f"A2A response has no text reply: {json.dumps(result)[:500]}")


def resolve_assistant_id(assistant_id: str, base_url: str = DEFAULT_URL) -> str:
    """A2A needs the assistant's UUID; map a graph name (e.g. ``ingestion_agent``) to it."""
    try:
        uuid.UUID(assistant_id)
        return assistant_id
    except ValueError:
        pass
    with httpx.Client(timeout=30) as client:
        resp = client.post(f"{base_url}/assistants/search",
                           json={"graph_id": assistant_id, "limit": 1})
        resp.raise_for_status()
        found = resp.json()
    if not found:
        raise RuntimeError(f"no assistant for graph {assistant_id!r} at {base_url}")
    return found[0]["assistant_id"]


def call_agent(payload: str, base_url: str = DEFAULT_URL, assistant_id: str = DEFAULT_ASSISTANT,
               context_id: str | None = None, timeout_s: float = 3600) -> dict[str, Any]:
    """Send ``payload`` as one A2A message and return the agent's JSON result."""
    message: dict[str, Any] = {
        "role": "user",
        "parts": [{"kind": "text", "text": payload}],
        "messageId": str(uuid.uuid4()),
    }
    if context_id is not None:
        message["contextId"] = context_id
    request = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": "message/send",
               "params": {"message": message}}
    target = resolve_assistant_id(assistant_id, base_url)
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(f"{base_url}/a2a/{target}", json=request)
        resp.raise_for_status()
        body = resp.json()
    if "error" in body:
        err = body["error"]
        raise RuntimeError(f"A2A error {err.get('code')}: {err.get('message')}")
    return json.loads(_reply_text(body["result"]))


def agent_card(base_url: str = DEFAULT_URL, assistant_id: str = DEFAULT_ASSISTANT) -> dict:
    with httpx.Client(timeout=30) as client:
        resp = client.get(f"{base_url}/.well-known/agent-card.json",
                          params={"assistant_id": resolve_assistant_id(assistant_id, base_url)})
        resp.raise_for_status()
        return resp.json()
