"""Chunking strategies, registered by the name used in config."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from langchain_core.documents import Document

from ragpipe.chunking import splitters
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


def _pieces(chunking: ChunkingConfig, size: int, overlap: int, separators, text: str) -> list[str]:
    """Split text, re-splitting any piece the real length function says is too long.

    LangChain's splitter adds up piece lengths, which is exact for characters but not
    for tokenizers (a joined chunk can count more tokens than its parts).
    """
    measure = splitters.length_function(chunking)
    out: list[str] = []
    for chunk in build_splitter(chunking, size, overlap, separators).split_text(text):
        excess = measure(chunk) - size
        if excess <= 0 or size == 1:
            out.append(chunk)
        else:
            out.extend(_pieces(chunking, max(1, size - excess), 0, separators, chunk))
    return out


def _split(chunking: ChunkingConfig, size: int, overlap: int, text: str,
           separators=None) -> list[tuple[str, int]]:
    """(chunk_text, offset_in_text) pairs, empty chunks dropped.

    Offsets are found by searching forward from the previous chunk's start. LangChain's
    add_start_index subtracts chunk_overlap from a character offset, which is wrong when
    lengths are measured in tokens.
    """
    located: list[tuple[str, int]] = []
    search_from = 0
    for piece in _pieces(chunking, size, overlap, separators, text):
        if not piece.strip():
            continue
        start = text.find(piece, search_from)
        if start < 0:
            start = text.find(piece)
        located.append((piece, start))
        if start >= 0:
            search_from = start + 1
    return located


@register("recursive")
def chunk_recursive(docs: list[Document], chunking: ChunkingConfig) -> ChunkOutput:
    p = chunking.params
    chunks = []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        for index, (text, start) in enumerate(_split(chunking, p.chunk_size, p.chunk_overlap, doc.page_content, p.separators)):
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
    parents, children = [], []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        child_index = 0
        for parent_index, (parent_text, parent_start) in enumerate(_split(chunking, p.parent_chunk_size, p.parent_overlap, doc.page_content)):
            parent_id = make_id(doc_id, "small_to_big", str(parent_start), content_hash(parent_text))
            parents.append(Document(page_content=parent_text, metadata={
                **doc.metadata,
                "strategy": "small_to_big",
                "level": "parent",
                "chunk_index": parent_index,
                "start_index": parent_start,
                "chunk_id": parent_id,
            }))
            for text, offset in _split(chunking, p.child_chunk_size, p.child_overlap, parent_text):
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
