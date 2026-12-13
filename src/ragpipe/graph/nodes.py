"""Graph nodes and routers. Each node does one stage with plain library code."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable

from langgraph.graph import END

from ragpipe.chunking.pipeline import run_chunking
from ragpipe.chunking.validate import validate_chunks
from ragpipe.config import Config
from ragpipe.crawling.web_loader import WebCrawlerLoader
from ragpipe.graph.state import PipelineState
from ragpipe.ingestion.pipeline import ingest_files
from ragpipe.io import read_jsonl, write_jsonl

FILES_DOCS = "documents.files.jsonl"
WEB_DOCS = "documents.web.jsonl"
DOCUMENTS = "documents.jsonl"

# Errors from these stages mean the run failed; the rest are warnings.
FAILING_STAGES = {"validate", "ingest_failed", "crawl_failed"}


def _cfg(state: PipelineState) -> Config:
    return Config.model_validate(state["config"])


def _out(cfg: Config) -> Path:
    return Path(cfg.output_dir)


def _err(stage: str, message: str) -> dict:
    return {"stage": stage, "message": message}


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
    return chunk_node_name(cfg.chunking.strategy) if "chunk" in stages else END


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


def crawl_web_node(state: PipelineState) -> dict:
    cfg = _cfg(state)
    result = asyncio.run(WebCrawlerLoader(cfg.crawling).acrawl())
    path = _out(cfg) / WEB_DOCS
    errors = [_err("crawl", e) for e in result.errors]
    if not result.documents and result.errors:
        # e.g. network down: keep the last good crawl instead of wiping it
        errors.append(_err("crawl_failed", f"no pages could be fetched; kept the previous {WEB_DOCS}"))
        return {"counts": {"web_documents": 0}, "errors": errors}
    write_jsonl(path, result.documents)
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
