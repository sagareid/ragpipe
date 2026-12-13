"""Invariant checks on chunk output: offsets, sizes, parent links, unique ids."""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document

from ragpipe.chunking.splitters import length_function
from ragpipe.config import ChunkingConfig
from ragpipe.io import read_jsonl


def _limit(chunking: ChunkingConfig, chunk: Document) -> int:
    p = chunking.params
    if chunking.strategy == "recursive":
        return p.chunk_size
    return p.parent_chunk_size if chunk.metadata.get("level") == "parent" else p.child_chunk_size


def validate_chunks(
    documents_path: Path,
    chunks_path: Path,
    parents_path: Path | None,
    chunking: ChunkingConfig,
) -> list[str]:
    texts = {d.metadata["doc_id"]: d.page_content for d in read_jsonl(documents_path)}
    chunks = read_jsonl(chunks_path)
    parents = read_jsonl(parents_path) if parents_path else []
    parent_ids = {p.metadata["chunk_id"] for p in parents}
    measure = length_function(chunking)
    errors: list[str] = []
    seen: set[str] = set()
    for chunk in [*parents, *chunks]:
        meta = chunk.metadata
        cid = meta.get("chunk_id", "?")
        if cid in seen:
            errors.append(f"{cid}: duplicate chunk_id")
        seen.add(cid)
        source = texts.get(meta.get("doc_id"))
        start = meta.get("start_index", -1)
        if source is None:
            errors.append(f"{cid}: doc_id {meta.get('doc_id')!r} not in documents")
        elif source[start:start + len(chunk.page_content)] != chunk.page_content:
            errors.append(f"{cid}: text does not match source at start_index {start}")
        size, limit = measure(chunk.page_content), _limit(chunking, chunk)
        if size > limit:
            errors.append(f"{cid}: too long ({size} > {limit})")
        if meta.get("level") == "child" and meta.get("parent_id") not in parent_ids:
            errors.append(f"{cid}: parent_id {meta.get('parent_id')!r} not found in parents")
    return errors
