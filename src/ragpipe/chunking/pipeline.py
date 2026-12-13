"""documents.jsonl -> chunks.jsonl (+ parents.jsonl) using the configured strategy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ragpipe.chunking import strategies
from ragpipe.config import ChunkingConfig
from ragpipe.io import read_jsonl, write_jsonl


@dataclass
class ChunkResult:
    chunks_path: Path
    parents_path: Path | None
    n_chunks: int
    n_parents: int


def run_chunking(documents_path: Path, out_dir: Path, chunking: ChunkingConfig) -> ChunkResult:
    documents_path, out_dir = Path(documents_path), Path(out_dir)
    if not documents_path.exists():
        raise FileNotFoundError(
            f"{documents_path} not found - run `ragpipe ingest` or `ragpipe crawl` first")
    output = strategies.CHUNKERS[chunking.strategy](read_jsonl(documents_path), chunking)
    chunks_path = out_dir / "chunks.jsonl"
    parents_path = out_dir / "parents.jsonl"
    n_chunks = write_jsonl(chunks_path, output.chunks)
    if output.parents:
        n_parents = write_jsonl(parents_path, output.parents)
        return ChunkResult(chunks_path, parents_path, n_chunks, n_parents)
    parents_path.unlink(missing_ok=True)
    return ChunkResult(chunks_path, None, n_chunks, 0)
