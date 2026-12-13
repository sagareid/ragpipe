"""Text cleaning and the source-document metadata contract (shared by files and web)."""

from __future__ import annotations

import re
import unicodedata
from pathlib import PurePath
from typing import Iterable

from langchain_core.documents import Document

from ragpipe.io import content_hash, make_id

_SPACES = re.compile(r"[ \t\f\v]+")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    lines = (_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    return _MANY_NEWLINES.sub("\n\n", "\n".join(lines)).strip()


def _default_title(source: str) -> str:
    if source.startswith(("http://", "https://")):
        return source
    return PurePath(source).stem or source


def finalize_documents(docs: Iterable[Document], source_type: str) -> list[Document]:
    """Clean text, drop empties, stamp contract metadata, dedupe by content (first wins)."""
    seen: set[str] = set()
    out: list[Document] = []
    for doc in docs:
        text = clean_text(doc.page_content)
        if not text:
            continue
        digest = content_hash(text)
        if digest in seen:
            continue
        seen.add(digest)
        meta = dict(doc.metadata)
        source = str(meta.get("source", ""))
        page = meta.get("page")
        meta.update(
            source=source,
            source_type=source_type,
            content_hash=digest,
            doc_id=make_id(source, "" if page is None else str(page), digest),
        )
        if not meta.get("title"):
            meta["title"] = _default_title(source)
        out.append(Document(page_content=text, metadata=meta))
    return out
