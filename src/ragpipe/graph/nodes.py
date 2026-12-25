"""Graph nodes and routers. Each node does one stage with plain library code."""

from __future__ import annotations

import asyncio
import os
import traceback
from functools import wraps
from pathlib import Path
from typing import Callable

import httpx
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END
from langgraph.types import interrupt

from ragpipe.chunking.pipeline import run_chunking
from ragpipe.chunking.validate import validate_chunks
from ragpipe.config import Config
from ragpipe.crawling.cache import CrawlCache
from ragpipe.crawling.web_loader import WebCrawlerLoader
from ragpipe.graph.state import PipelineState
from ragpipe.ingestion.pipeline import ingest_files
from ragpipe.io import read_jsonl, write_jsonl
from ragpipe.observability import SECRET_VARS, scrub

FILES_DOCS = "documents.files.jsonl"
WEB_DOCS = "documents.web.jsonl"
DOCUMENTS = "documents.jsonl"
CRAWL_CACHE = "crawl_cache.json"

# Errors from these stages mean the run failed; the rest are warnings.
FAILING_STAGES = {"validate", "ingest_failed", "crawl_failed", "index_failed"}


def _cfg(state: PipelineState) -> Config:
    return Config.model_validate(state["config"])


def _out(cfg: Config) -> Path:
    return Path(cfg.output_dir)


def _err(stage: str, message: str) -> dict:
    return {"stage": stage, "message": scrub(message)}


def is_network_error(exc: Exception) -> bool:
    """A failure that may not happen again: the connection, a timeout, or a busy server."""
    import requests
    import urllib3

    if isinstance(exc, (ConnectionError, TimeoutError, httpx.TransportError,
                        requests.ConnectionError, requests.Timeout,
                        urllib3.exceptions.MaxRetryError, urllib3.exceptions.ProtocolError,
                        urllib3.exceptions.TimeoutError)):
        return True
    if not type(exc).__module__.startswith("pinecone"):  # without importing it
        return False
    if type(exc).__name__ == "PineconeProtocolError":
        return True
    return getattr(exc, "status", None) in (429, 500, 502, 503, 504)


def leaks_secret(text: str) -> bool:
    return any(len(value := os.environ.get(name, "").strip()) >= 8 and value in text
               for name in SECRET_VARS)


def without_secrets(node: Callable) -> Callable:
    """LangGraph writes a node's exception into the checkpoint, so a key must not be in it.

    Such an exception is replaced by one with the key masked; others pass unchanged.
    """
    @wraps(node)
    def run(state: PipelineState) -> dict:
        try:
            return node(state)
        except GraphBubbleUp:  # an approval pause
            raise
        except Exception as exc:
            if not leaks_secret("".join(traceback.format_exception(exc))):
                raise
            kind = next((k for k in (FileNotFoundError, ValueError) if isinstance(exc, k)),
                        ConnectionError if is_network_error(exc) else RuntimeError)
            raise kind(scrub(f"{type(exc).__name__}: {exc}")) from None

    return run


def _has_files(cfg: Config) -> bool:
    return bool(cfg.ingestion.paths)


def _has_web(cfg: Config) -> bool:
    return bool(cfg.crawling.seeds or cfg.crawling.sitemaps)


def chunk_node_name(strategy: str) -> str:
    return f"chunk_{strategy}"


def plan(state: PipelineState) -> dict:
    cfg, stages = _cfg(state), state.get("stages", [])
    errors = []
    if "ingest" in stages and not _has_files(cfg):
        errors.append(_err("plan", "ingest requested but ingestion.paths is empty - skipping files"))
    if "crawl" in stages and not _has_web(cfg):
        errors.append(_err("plan", "crawl requested but crawling.seeds/sitemaps are empty - skipping web"))
    return {"errors": errors}


def route_after_plan(state: PipelineState) -> list[str] | str:
    cfg, stages = _cfg(state), state.get("stages", [])
    targets = []
    if "ingest" in stages and _has_files(cfg):
        targets.append("ingest_files")
    if "crawl" in stages and _has_web(cfg):
        targets.append("crawl_web")
    if targets:
        return targets
    if "chunk" in stages:
        return chunk_node_name(cfg.chunking.strategy)
    return "approve_index" if "index" in stages else END


def ingest_files_node(state: PipelineState) -> dict:
    cfg = _cfg(state)
    result = ingest_files(cfg.ingestion)
    path = _out(cfg) / FILES_DOCS
    errors = [_err("ingest", e) for e in result.errors]
    if not result.documents and result.errors:
        # e.g. an unmounted folder: keep the last good output instead of wiping it
        errors.append(_err("ingest_failed", f"no documents could be read; kept the previous {FILES_DOCS}"))
        return {"counts": {"files_documents": 0}, "errors": errors}
    write_jsonl(path, result.documents)
    return {"files_docs_path": str(path),
            "counts": {"files_documents": len(result.documents)}, "errors": errors}


def _previous_web(path: Path) -> dict:
    """The last crawl's documents by URL; none if the file is missing or damaged."""
    try:
        return {doc.metadata["source"]: doc for doc in read_jsonl(path)}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def crawl_web_node(state: PipelineState) -> dict:
    cfg = _cfg(state)
    path, cache_path = _out(cfg) / WEB_DOCS, _out(cfg) / CRAWL_CACHE
    cache = CrawlCache.load(cache_path)
    result = asyncio.run(WebCrawlerLoader(cfg.crawling, _previous_web(path), cache).acrawl())
    errors = [_err("crawl", e) for e in result.errors]
    if result.errors and (result.reused_only or not result.documents):
        # e.g. network down: keep the last good crawl instead of wiping it
        errors.append(_err("crawl_failed", f"no pages could be fetched; kept the previous {WEB_DOCS}"))
        return {"counts": {"web_documents": 0}, "errors": errors}
    write_jsonl(path, result.documents)
    cache.save(cache_path)  # after the documents it describes
    return {"web_docs_path": str(path),
            "counts": {"web_documents": len(result.documents)}, "errors": errors}


def merge_dedupe(state: PipelineState) -> dict:
    """Combine the latest files and web outputs (this run or earlier ones) into documents.jsonl.

    Output of a source that is no longer configured is deleted, so dropping a source
    drops its documents.
    """
    cfg = _cfg(state)
    out = _out(cfg)
    if not _has_files(cfg):
        (out / FILES_DOCS).unlink(missing_ok=True)
    if not _has_web(cfg):
        (out / WEB_DOCS).unlink(missing_ok=True)
        (out / CRAWL_CACHE).unlink(missing_ok=True)
    seen, merged = set(), []
    for name in (FILES_DOCS, WEB_DOCS):
        path = out / name
        if not path.exists():
            continue
        for doc in read_jsonl(path):
            if doc.metadata["content_hash"] not in seen:
                seen.add(doc.metadata["content_hash"])
                merged.append(doc)
    path = out / DOCUMENTS
    write_jsonl(path, merged)
    return {"documents_path": str(path), "counts": {"documents": len(merged)}}


def route_to_chunker(state: PipelineState) -> str:
    cfg = _cfg(state)
    return chunk_node_name(cfg.chunking.strategy) if "chunk" in state.get("stages", []) else END


def make_chunk_node(strategy: str) -> Callable[[PipelineState], dict]:
    def chunk(state: PipelineState) -> dict:
        cfg = _cfg(state)
        out = _out(cfg)
        res = run_chunking(out / DOCUMENTS, out, cfg.chunking)
        return {"documents_path": str(out / DOCUMENTS),
                "chunks_path": str(res.chunks_path),
                "parents_path": str(res.parents_path) if res.parents_path else None,
                "counts": {"chunks": res.n_chunks, "parents": res.n_parents}}
    chunk.__name__ = chunk_node_name(strategy)
    return chunk


def validate(state: PipelineState) -> dict:
    cfg = _cfg(state)
    parents = state.get("parents_path")
    errors = validate_chunks(Path(state["documents_path"]), Path(state["chunks_path"]),
                             Path(parents) if parents else None, cfg.chunking)
    return {"errors": [_err("validate", e) for e in errors]}


def route_after_validate(state: PipelineState) -> str:
    """Index only when asked to, and never after a failed step."""
    if "index" not in state.get("stages", []):
        return END
    if any(e["stage"] in FAILING_STAGES for e in state.get("errors", [])):
        return END
    return "approve_index"


def approve_index(state: PipelineState) -> dict:
    """Pause for a person before the index shrinks by more than half.

    LangGraph runs this node again on resume, so it only reads. A yes counts for the counts
    that were shown; if they have changed since, it asks again. Without a person it passes
    through, and ``run_indexing`` refuses the shrink.
    """
    if "index" not in state.get("stages", []) or not state.get("can_ask"):
        return {}
    from ragpipe.indexing.pipeline import check_shrink
    from ragpipe.indexing.prepare import IndexingError

    cfg = _cfg(state)
    try:
        shrink = check_shrink(cfg, _out(cfg))
    except IndexingError as exc:
        return {"errors": [_err("index_failed", str(exc))]}
    if shrink is None or shrink.new == 0:  # no approval lets zero chunks through
        return {}
    pause = {"recorded": shrink.recorded, "new": shrink.new, "namespace": shrink.namespace}
    while True:
        answer = interrupt(pause)
        if not answer["approved"]:
            return {"errors": [_err("index_failed", (
                f"the shrink of namespace {shrink.namespace!r} from {shrink.recorded} to "
                f"{shrink.new} chunks was not approved; the index is unchanged"))]}
        if (answer["recorded"], answer["new"]) == (shrink.recorded, shrink.new):
            return {"approved_count": shrink.new}


def route_after_approval(state: PipelineState) -> str:
    failed = any(e["stage"] == "index_failed" for e in state.get("errors", []))
    return END if failed else "embed_index"


def embed_index_node(state: PipelineState) -> dict:
    if "index" not in state.get("stages", []):
        return {}
    from ragpipe.indexing.pipeline import run_indexing
    from ragpipe.indexing.prepare import IndexingError

    cfg = _cfg(state)
    try:
        result = run_indexing(cfg, _out(cfg), state.get("approved_count"))
    except IndexingError as exc:
        return {"errors": [_err("index_failed", str(exc))]}
    return {"counts": {"index_added": result.added, "index_skipped": result.skipped,
                       "index_deleted": result.deleted}}
