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


@register("small_to_big")
def chunk_small_to_big(docs: list[Document], chunking: ChunkingConfig) -> ChunkOutput:
    """Parents for the LLM, children (pointing at their parent) for search."""
    p = chunking.params
    parent_splitter = build_splitter(chunking, p.parent_chunk_size, p.parent_overlap)
    child_splitter = build_splitter(chunking, p.child_chunk_size, p.child_overlap)
    parents, children = [], []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        child_index = 0
        for parent_index, (parent_text, parent_start) in enumerate(_split(parent_splitter, doc.page_content)):
            parent_id = make_id(doc_id, "small_to_big", str(parent_start), content_hash(parent_text))
            parents.append(Document(page_content=parent_text, metadata={
                **doc.metadata,
                "strategy": "small_to_big",
                "level": "parent",
                "chunk_index": parent_index,
                "start_index": parent_start,
                "chunk_id": parent_id,
            }))
            for text, offset in _split(child_splitter, parent_text):
                start = parent_start + offset
                children.append(Document(page_content=text, metadata={
                    **doc.metadata,
                    "strategy": "small_to_big",
                    "level": "child",
                    "parent_id": parent_id,
                    "chunk_index": child_index,
                    "start_index": start,
                    "chunk_id": make_id(parent_id, "child", str(start), content_hash(text)),
                }))
                child_index += 1
    return ChunkOutput(chunks=children, parents=parents)
