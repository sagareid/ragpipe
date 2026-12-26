"""Search the chunks, then hand back the passages they belong to.

A small_to_big child stands for its parent, whose text and position it carries. A recursive
chunk is its own passage.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config
from ragpipe.indexing.prepare import IndexingError
from ragpipe.indexing.stores import open_store, search_with_similarity
from ragpipe.query.keyword import KeywordIndex, fuse
from ragpipe.query.rerank import Reranker

__all__ = ["Searcher", "Source", "open_store", "retrieve"]


@dataclass
class Source:
    text: str
    source: str
    title: str
    start_index: int
    score: float  # of the best matching chunk; higher is better, see Searcher.score_kind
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


def _check_titles(found: list[tuple[Document, float]], wanted: bool) -> None:
    """Every chunk must have been indexed with the ``chunking.title_in_chunks`` in use."""
    if any(bool(doc.metadata.get("title_in_chunks")) != wanted for doc, _ in found):
        built, setting = ("without", "on") if wanted else ("with", "off")
        raise IndexingError(
            f"This index was built {built} titles, but `chunking.title_in_chunks` is {setting}. "
            "Run `ragpipe index` with the same config and options, then search again.")


class Searcher:
    """The three steps of a search: ``search``, ``rerank``, then ``sources``.

    The keyword index and the reranker are created on first use and kept, so one Searcher
    serves many questions.
    """

    def __init__(self, cfg: Config, store: VectorStore):
        self.cfg = cfg
        self.store = store
        self._keywords: KeywordIndex | None = None
        self._reranker: Reranker | None = None

    @property
    def score_kind(self) -> str:
        """What the scores of ``sources`` are. Only similarities are comparable across runs."""
        settings = self.cfg.retrieval
        if settings.rerank is not None:
            return f"reranker {settings.rerank.model}"
        return "reciprocal rank fusion" if settings.mode == "hybrid" else "similarity"

    def _keyword_index(self) -> KeywordIndex:
        if self._keywords is None:
            chunking = self.cfg.chunking
            self._keywords = KeywordIndex.from_dir(self.cfg.output_dir, chunking.strategy,
                                                   chunking.title_in_chunks)
            store = self.cfg.vector_store
            self._keywords.lists_match = store is None or store.provider != "chroma"
        return self._keywords

    def _model(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker(self.cfg.retrieval.rerank)
        return self._reranker

    def load(self) -> None:
        """Create now what the config needs, so that no question pays for it."""
        if self.cfg.retrieval.mode == "hybrid":
            self._keyword_index()
        if self.cfg.retrieval.rerank is not None:
            self._model().load()

    def search(self, question: str) -> list[tuple[Document, float]]:
        """At most ``retrieval.k`` chunks, best first.

        Raises ``IndexingError`` when the index does not match ``chunking.title_in_chunks``.
        """
        check_question(question)
        settings = self.cfg.retrieval
        # Before the store is asked, so that a refusal costs nothing.
        keywords = self._keyword_index() if settings.mode == "hybrid" else None
        dense = search_with_similarity(self.store, question, settings.k, settings.filter)
        # Before merging: keyword results come from the files, not from the index.
        _check_titles(dense, self.cfg.chunking.title_in_chunks)
        if keywords is None:
            return dense
        matched = keywords.search(question, settings.k, settings.filter)
        return fuse([[doc for doc, _ in dense], [doc for doc, _ in matched]], settings.k)

    def rerank(self, question: str,
               candidates: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
        """The candidates rescored and reordered, or unchanged when reranking is off."""
        if self.cfg.retrieval.rerank is None:
            return candidates
        return self._model().rerank(question, [doc for doc, _ in candidates])

    def sources(self, candidates: list[tuple[Document, float]]) -> list[Source]:
        """The best ``retrieval.max_sources`` passages the candidates belong to."""
        return _collapse(candidates)[:self.cfg.retrieval.max_sources]


def retrieve(question: str, cfg: Config, store: VectorStore) -> list[Source]:
    """The best ``retrieval.max_sources`` passages for one question."""
    searcher = Searcher(cfg, store)
    return searcher.sources(searcher.rerank(question, searcher.search(question)))
