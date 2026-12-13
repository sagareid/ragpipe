"""Length functions and LangChain splitter construction."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from ragpipe.config import ChunkingConfig


@lru_cache(maxsize=4)
def _tokenizer(name: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # optional extra
        raise ImportError("length_fn 'tokens' needs transformers; install with: pip install -e '.[tokens]'") from exc
    return AutoTokenizer.from_pretrained(name)


def length_function(chunking: ChunkingConfig) -> Callable[[str], int]:
    if chunking.length_fn == "chars":
        return len
    tok = _tokenizer(chunking.tokenizer)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def build_splitter(
    chunking: ChunkingConfig,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | str | None = None,
) -> RecursiveCharacterTextSplitter:
    if separators == "markdown":
        separators = RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN)
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=length_function(chunking),
        add_start_index=True,
    )
