"""Map file extensions to LangChain document loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import chardet
from langchain_community.document_loaders import (
    BSHTMLLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.document_loaders import BaseLoader


def detect_encoding(path: Path) -> str:
    """UTF-8 if it decodes, else chardet's guess (latin-1 as last resort).

    Done here instead of TextLoader(autodetect_encoding=True), whose helper
    breaks on chardet>=7 (it passes chardet's new ``mime_type`` key along).
    """
    raw = Path(path).read_bytes()
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError:
        return chardet.detect(raw)["encoding"] or "latin-1"


def _text(path: Path) -> BaseLoader:
    return TextLoader(str(path), encoding=detect_encoding(path))


def _html(path: Path) -> BaseLoader:
    return BSHTMLLoader(str(path), open_encoding="utf-8", get_text_separator="\n")


LOADERS: dict[str, Callable[[Path], BaseLoader]] = {
    ".pdf": lambda p: PyPDFLoader(str(p)),
    ".docx": lambda p: Docx2txtLoader(str(p)),
    ".md": _text,
    ".txt": _text,
    ".html": _html,
    ".htm": _html,
}


def source_type_for(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    return "html" if ext == "htm" else ext
