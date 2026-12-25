"""Graph state: small values and file paths only; documents live in JSONL files."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


def merge_counts(a: dict | None, b: dict | None) -> dict:
    return {**(a or {}), **(b or {})}


class PipelineState(TypedDict, total=False):
    config: dict
    stages: list[str]
    files_docs_path: str | None
    web_docs_path: str | None
    documents_path: str
    chunks_path: str
    parents_path: str | None
    can_ask: bool  # whether a person can answer an approval pause
    approved_count: int | None  # the chunk count a person accepted a shrink to
    counts: Annotated[dict[str, int], merge_counts]
    errors: Annotated[list[dict], operator.add]
