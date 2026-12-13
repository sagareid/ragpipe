"""Stable ids, hashing and JSONL storage for LangChain Documents."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_id(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:32]


def write_jsonl(path: Path, docs: Iterable[Document]) -> int:
    """Write documents atomically (temp file + rename); returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps({"page_content": doc.page_content, "metadata": doc.metadata},
                                ensure_ascii=False))
            fh.write("\n")
            count += 1
    os.replace(tmp, path)
    return count


def read_jsonl(path: Path) -> list[Document]:
    docs = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs
