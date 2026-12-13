"""Parse an agent payload (YAML config text) and enforce where it may read and write."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ragpipe.config import Config

STAGES = ("ingest", "crawl", "chunk")
_FENCE = re.compile(r"^\s*`{3}[\w-]*\s*\n(.*?)\n\s*`{3}\s*$", re.DOTALL)


@dataclass(frozen=True)
class AgentRequest:
    config: Config
    stages: list[str]
    resume: str | None


def message_text(content: str | list) -> str:
    """Text of a message whose content is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def parse_request(text: str) -> AgentRequest:
    if not text or not text.strip():
        raise ValueError("empty payload")
    match = _FENCE.match(text)
    try:
        data = yaml.safe_load(match.group(1) if match else text)
    except yaml.YAMLError as exc:
        raise ValueError(f"payload is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("payload must be a YAML mapping of config keys")
    stages = data.pop("stages", list(STAGES))
    if isinstance(stages, str):
        stages = [stages]
    if not isinstance(stages, list):
        raise ValueError(f"stages must be a list of {list(STAGES)}")
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage(s) {unknown}; allowed: {list(STAGES)}")
    resume = data.pop("resume", None)
    return AgentRequest(config=Config.model_validate(data), stages=list(stages),
                        resume=None if resume is None else str(resume))


def allowed_roots() -> list[Path]:
    raw = os.environ.get("RAGPIPE_ALLOWED_ROOTS", "corpus")
    return [Path(p).resolve() for p in raw.split(os.pathsep) if p]


def data_root() -> Path:
    return Path(os.environ.get("RAGPIPE_DATA_ROOT", "data")).resolve()


def check_paths(config: Config) -> None:
    roots = allowed_roots()
    for path in config.ingestion.paths:
        resolved = Path(path).resolve()
        if not any(resolved.is_relative_to(root) for root in roots):
            raise ValueError(f"ingestion path {path} is outside the allowed roots: "
                             f"{[str(r) for r in roots]}")
    out, root = Path(config.output_dir).resolve(), data_root()
    if not out.is_relative_to(root):
        raise ValueError(f"output_dir {config.output_dir} is outside {root}")
