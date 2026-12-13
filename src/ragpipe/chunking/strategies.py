"""Chunking strategies, registered by the name used in config."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.documents import Document

from ragpipe.chunking.splitters import build_splitter
from ragpipe.config import ChunkingConfig
from ragpipe.io import content_hash, make_id


@dataclass
class ChunkOutput:
    chunks: list[Document]
    parents: list[Document] = field(default_factory=list)


Chunker = Callable[[list[Document], ChunkingConfig], ChunkOutput]
CHUNKERS: dict[str, Chunker] = {}


def register(name: str) -> Callable[[Chunker], Chunker]:
    def deco(fn: Chunker) -> Chunker:
        CHUNKERS[name] = fn
        return fn
    return deco


def _split(splitter, text: str) -> list[tuple[str, int]]:
    """(chunk_text, offset_in_text) pairs, empty chunks dropped."""
    pieces = splitter.create_documents([text])
    return [(p.page_content, p.metadata["start_index"]) for p in pieces if p.page_content.strip()]


@register("recursive")
def chunk_recursive(docs: list[Document], chunking: ChunkingConfig) -> ChunkOutput:
    p = chunking.params
    splitter = build_splitter(chunking, p.chunk_size, p.chunk_overlap, p.separators)
    chunks = []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        for index, (text, start) in enumerate(_split(splitter, doc.page_content)):
            meta = {
                **doc.metadata,
                "strategy": "recursive",
                "chunk_index": index,
                "start_index": start,
                "chunk_id": make_id(doc_id, "recursive", str(start), content_hash(text)),
            }
            chunks.append(Document(page_content=text, metadata=meta))
    return ChunkOutput(chunks=chunks)
