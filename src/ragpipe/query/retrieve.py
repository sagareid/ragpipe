"""Search the chunks, then hand back the passages they belong to.

A small_to_big child stands for its parent, whose text and position it carries. A recursive
chunk is its own passage.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config
from ragpipe.indexing.stores import open_store, search_with_similarity

__all__ = ["Source", "open_store", "retrieve"]


@dataclass
class Source:
    text: str
    source: str
    title: str
    start_index: int
    score: float  # of the best matching chunk; higher is better
    chunk_ids: list[str]


def check_question(question: str) -> None:
    """Separate from ``retrieve`` so it can run before a model is loaded."""
    if not question.strip():
        raise ValueError("the question is blank")


def _collapse(found: list[tuple[Document, float]]) -> list[Source]:
    """One ``Source`` per passage, best first.

    A passage is its source, position and text, so copies that two output folders stored in
    one namespace count once.
    """
    scores: dict[tuple[str, int, str], float] = {}
    titles: dict[tuple[str, int, str], str] = {}
    chunks: dict[tuple[str, int, str], set[tuple[int, str]]] = {}
    for doc, score in found:
        meta = doc.metadata
        start = int(meta["start_index"])  # Pinecone returns numbers as floats
        if "parent_text" in meta:
            key = (meta["source"], int(meta["parent_start_index"]), meta["parent_text"])
        else:
            key = (meta["source"], start, doc.page_content)
        scores[key] = max(score, scores.get(key, score))
        titles.setdefault(key, meta.get("title", ""))
        chunks.setdefault(key, set()).add((start, meta["chunk_id"]))
    return [Source(text=text, source=source, title=titles[source, start, text],
                   start_index=start, score=scores[source, start, text],
                   chunk_ids=[chunk_id for _, chunk_id in sorted(chunks[source, start, text])])
            for source, start, text in sorted(scores, key=lambda key: (-scores[key], key))]


def retrieve(question: str, cfg: Config, store: VectorStore) -> list[Source]:
    """The best ``retrieval.max_sources`` passages among the ``retrieval.k`` closest chunks."""
    check_question(question)
    settings = cfg.retrieval
    found = search_with_similarity(store, question, settings.k, settings.filter)
    return _collapse(found)[:settings.max_sources]
