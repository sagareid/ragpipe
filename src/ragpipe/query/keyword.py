"""BM25 keyword search over the chunks on disk, and merging its ranking with dense search.

The index is built in memory from the output folder's chunks.jsonl, with the metadata that
indexing stored, and nothing is written. rank_bm25 is imported only when an index is built.
"""

from __future__ import annotations

import re
from importlib.util import find_spec
from pathlib import Path

from langchain_core.documents import Document

from ragpipe.indexing.prepare import IndexingError, prepare_chunks
from ragpipe.io import read_jsonl

# A dot between two digits stays inside the token, so that 2.0 and v3.1 are found.
_TOKEN = re.compile(r"\w+(?:(?<=\d)\.(?=\d)\w+)*")


def tokenize(text: str) -> list[str]:
    """Lowercased words and numbers, the same for chunks and questions."""
    return _TOKEN.findall(text.lower())


def _best_first(found: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
    return sorted(found, key=lambda pair: (-pair[1], pair[0].metadata["chunk_id"]))


class KeywordIndex:
    def __init__(self, docs: list[Document]):
        # Pinecone matches a filter value against any item of a list; Chroma does not.
        self.lists_match = True
        self._docs = list({doc.metadata["chunk_id"]: doc for doc in docs}.values())
        tokens = [tokenize(doc.page_content) for doc in self._docs]
        self._words = [set(words) for words in tokens]
        self._bm25 = None
        if any(tokens):  # BM25Okapi divides by zero when there is no word at all
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(tokens)

    @classmethod
    def from_dir(cls, out_dir: Path, strategy: str,
                 title_in_chunks: bool = False) -> "KeywordIndex":
        """The chunks in ``out_dir``, which must be of the ``strategy`` being searched, prepared
        as for the index."""
        try:
            installed = find_spec("rank_bm25") is not None
        except ValueError:  # what find_spec raises for a module blocked in sys.modules
            installed = False
        if not installed:
            raise ValueError("hybrid search needs rank_bm25: pip install -e '.[index]'")
        path = Path(out_dir) / "chunks.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - hybrid search reads it, so run "
                                    "`ragpipe chunk` first")
        chunks = read_jsonl(path)
        others = {str(chunk.metadata.get("strategy")) for chunk in chunks} - {strategy}
        if others:
            raise IndexingError(
                f"{path} holds {', '.join(sorted(others))} chunks, but {strategy} is being "
                "searched; set output_dir to the folder with those chunks, or run "
                "`ragpipe chunk` again")
        parents_path = path.with_name("parents.jsonl")
        needs_parents = any(c.metadata.get("parent_id") is not None for c in chunks)
        parents = read_jsonl(parents_path) if needs_parents and parents_path.exists() else []
        return cls(prepare_chunks(chunks, parents, title_in_chunks))

    def _matches(self, metadata: dict, wanted: dict[str, str]) -> bool:
        for key, value in wanted.items():
            held = metadata.get(key)
            if isinstance(held, list) and self.lists_match:
                if value not in held:
                    return False
            elif held != value:
                return False
        return True

    def search(self, question: str, k: int,
               filter: dict[str, str]) -> list[tuple[Document, float]]:
        """The ``k`` best chunks that share a word with the question and match ``filter``.

        A BM25 score can be zero or below for a word that many chunks hold, so it only orders
        the matches.
        """
        asked = tokenize(question)
        if self._bm25 is None or not asked:
            return []
        wanted = set(asked)
        matching = [n for n, words in enumerate(self._words)
                    if words & wanted and self._matches(self._docs[n].metadata, filter)]
        if not matching:
            return []
        scores = self._bm25.get_scores(asked)
        return _best_first([(self._docs[n], float(scores[n])) for n in matching])[:k]


def fuse(rankings: list[list[Document]], k: int, c: int = 60) -> list[tuple[Document, float]]:
    """Reciprocal rank fusion: each chunk scores ``sum(1 / (c + rank))``, ranks from 1.

    Chunks are matched by ``chunk_id``. A chunk repeated in one ranking counts once, at its
    best rank.
    """
    docs: dict[str, Document] = {}
    scores: dict[str, float] = {}
    for ranking in rankings:
        seen: set[str] = set()
        for rank, doc in enumerate(ranking, 1):
            chunk_id = doc.metadata["chunk_id"]
            if chunk_id not in seen:
                seen.add(chunk_id)
                docs.setdefault(chunk_id, doc)
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (c + rank)
    return _best_first([(docs[chunk_id], score) for chunk_id, score in scores.items()])[:k]
