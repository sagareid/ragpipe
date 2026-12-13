"""Discover files, load them with LangChain loaders, clean and dedupe."""

from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.documents import Document

from ragpipe.config import IngestionConfig
from ragpipe.documents import finalize_documents
from ragpipe.ingestion.loaders import LOADERS, source_type_for

log = logging.getLogger(__name__)


@dataclass
class IngestResult:
    documents: list[Document] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _wanted(path: Path, include: list[str]) -> bool:
    return path.suffix.lower() in LOADERS and any(fnmatch.fnmatch(path.name, pat) for pat in include)


def discover_files(paths: list[Path], include: list[str]) -> list[Path]:
    found: set[Path] = set()
    for root in paths:
        root = Path(root)
        if root.is_file():
            candidates = [root]
        else:
            # skip symlinks that lead outside the folder (e.g. inside a cloned repo)
            base = root.resolve()
            candidates = (p for p in root.rglob("*")
                          if p.is_file() and p.resolve().is_relative_to(base))
        found.update(p.resolve() for p in candidates if _wanted(p, include))
    return sorted(found)


def ingest_files(cfg: IngestionConfig) -> IngestResult:
    result = IngestResult()
    for root in cfg.paths:
        if not Path(root).exists():
            result.errors.append(f"{root}: path does not exist")
    seen: set[str] = set()
    for path in discover_files(cfg.paths, cfg.include):
        try:
            loaded = list(LOADERS[path.suffix.lower()](path).lazy_load())
        except Exception as exc:  # one bad file must not stop the run
            log.warning("failed to load %s: %s", path, exc)
            result.errors.append(f"{path}: {exc}")
            continue
        for doc in finalize_documents(loaded, source_type_for(path)):
            if doc.metadata["content_hash"] not in seen:
                seen.add(doc.metadata["content_hash"])
                result.documents.append(doc)
    return result
