"""Turn chunks into documents a vector store accepts.

The output depends only on the content, so unchanged chunks are not embedded again.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.documents import Document

from ragpipe.indexing.titles import clean_title

MAX_BYTES = 40_960  # Pinecone's metadata limit per record; the chunk text is stored there too
_VOLATILE = ("fetched_at",)  # changes on every crawl, even when the page does not


class IndexingError(ValueError):
    """Chunks cannot be indexed as they are."""


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _storable(metadata: dict) -> dict:
    """Drop nulls and volatile keys; lists become string lists and dicts become JSON."""
    out = {}
    for key, value in metadata.items():
        if value is None or key in _VOLATILE:
            continue
        if isinstance(value, dict):
            value = _text(value)
        elif isinstance(value, list):
            value = [_text(item) for item in value]
        out[key] = value
    return out


def prepare_chunks(chunks: list[Document], parents: list[Document],
                   title_in_chunks: bool = False) -> list[Document]:
    """Copies of ``chunks`` with parent text attached and store-safe metadata.

    With ``title_in_chunks``, the text to be searched starts with the document's clean title.
    The passage, the parent, stays as it is.
    """
    by_id = {p.metadata["chunk_id"]: p for p in parents}
    out = []
    for chunk in chunks:
        metadata = _storable(chunk.metadata)
        chunk_id = metadata.get("chunk_id", "?")
        parent_id = metadata.get("parent_id")
        if parent_id is not None:
            parent = by_id.get(parent_id)
            if parent is None:
                raise IndexingError(f"chunk {chunk_id}: parent {parent_id!r} not found; "
                                    "run `ragpipe chunk` again")
            metadata["parent_text"] = parent.page_content
            metadata["parent_start_index"] = parent.metadata["start_index"]
        text = chunk.page_content
        if title_in_chunks:
            if parent_id is None:  # the chunk is the passage, which must not change
                raise IndexingError(f"chunk {chunk_id}: chunking.title_in_chunks needs "
                                    "small_to_big chunks; run `ragpipe chunk` again")
            metadata["title_in_chunks"] = True
            title = clean_title(_text(metadata.get("title", "")))
            if title:
                text = f"{title}\n\n{text}"
            else:
                metadata["title_missing"] = True
        size = (len(text.encode("utf-8"))
                + len(json.dumps(metadata, ensure_ascii=False).encode("utf-8")))
        if size > MAX_BYTES:
            raise IndexingError(f"chunk {chunk_id}: text and metadata are {size} bytes, over the "
                                f"{MAX_BYTES} limit; use smaller chunks")
        out.append(Document(page_content=text, metadata=metadata))
    return out
