"""Pipeline configuration: YAML file validated by pydantic, with CLI overrides."""

from __future__ import annotations

import re
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, Sequence
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IngestionConfig(_Model):
    paths: list[Path] = []
    include: list[str] = ["*.pdf", "*.docx", "*.md", "*.txt", "*.html", "*.htm"]


class CrawlingConfig(_Model):
    seeds: list[str] = []
    sitemaps: list[str] = []
    max_depth: int = Field(2, ge=0)
    max_pages: int = Field(200, ge=1)
    allowed_domains: list[str] = []
    include_patterns: list[str] = []
    exclude_patterns: list[str] = []
    concurrency: int = Field(5, ge=1)
    delay_s: float = Field(0.5, ge=0)
    timeout_s: float = Field(20, gt=0)
    retries: int = Field(2, ge=0)
    user_agent: str = "ragpipe-crawler/0.1"
    respect_robots: bool = True

    @field_validator("seeds", "sitemaps")
    @classmethod
    def _absolute_urls(cls, urls: list[str]) -> list[str]:
        for url in urls:
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.netloc:
                raise ValueError(f"{url!r} must be an absolute http(s) URL")
        return urls

    @field_validator("include_patterns", "exclude_patterns")
    @classmethod
    def _valid_regexes(cls, patterns: list[str]) -> list[str]:
        for pattern in patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from exc
        return patterns


class RecursiveParams(_Model):
    chunk_size: int = Field(800, ge=1)
    chunk_overlap: int = Field(100, ge=0)
    separators: list[str] | Literal["markdown"] | None = None

    @model_validator(mode="after")
    def _check(self) -> "RecursiveParams":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class SmallToBigParams(_Model):
    parent_chunk_size: int = Field(1024, ge=1)
    parent_overlap: int = Field(0, ge=0)
    child_chunk_size: int = Field(256, ge=1)
    child_overlap: int = Field(32, ge=0)

    @model_validator(mode="after")
    def _check(self) -> "SmallToBigParams":
        if self.child_chunk_size >= self.parent_chunk_size:
            raise ValueError("child_chunk_size must be smaller than parent_chunk_size")
        if self.parent_overlap >= self.parent_chunk_size:
            raise ValueError("parent_overlap must be smaller than parent_chunk_size")
        if self.child_overlap >= self.child_chunk_size:
            raise ValueError("child_overlap must be smaller than child_chunk_size")
        return self


PARAMS_BY_STRATEGY: dict[str, type[_Model]] = {
    "recursive": RecursiveParams,
    "small_to_big": SmallToBigParams,
}


class ChunkingConfig(_Model):
    strategy: Literal["recursive", "small_to_big"] = "recursive"
    length_fn: Literal["chars", "tokens"] = "chars"
    tokenizer: str = "Qwen/Qwen3-Embedding-0.6B"
    params: RecursiveParams | SmallToBigParams = Field(default_factory=RecursiveParams)
    title_in_chunks: bool = False  # the document's title before each searched chunk

    @model_validator(mode="before")
    @classmethod
    def _params_for_strategy(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        model = PARAMS_BY_STRATEGY.get(data.get("strategy", "recursive"))
        if model is None:
            return data  # let the strategy Literal report the error
        params = data.get("params")
        if isinstance(params, BaseModel):
            return data
        return {**data, "params": model.model_validate(params or {})}

    @model_validator(mode="after")
    def _titles_need_parents(self) -> "ChunkingConfig":
        if self.title_in_chunks and self.strategy != "small_to_big":
            raise ValueError("chunking.title_in_chunks works only with small_to_big, because a "
                             "recursive chunk is also the passage sent to Gemini; add "
                             "--set chunking.title_in_chunks=false")
        return self

    @model_validator(mode="after")
    def _tokenizer_available(self) -> "ChunkingConfig":
        if self.length_fn == "tokens" and find_spec("transformers") is None:
            raise ValueError("length_fn 'tokens' needs transformers: pip install -e '.[tokens]'")
        return self


class ObservabilityConfig(_Model):
    provider: Literal["langfuse"] = "langfuse"
    environment: str = "development"
    capture_content: bool = True


class EmbeddingConfig(_Model):
    provider: Literal["huggingface"]
    model: str
    device: Literal["auto", "cuda", "cpu"] = "auto"
    batch_size: int = Field(16, ge=1)
    max_seq_length: int = Field(512, ge=1)


class VectorStoreConfig(_Model):
    provider: Literal["pinecone", "chroma"] = "pinecone"
    index: str = "ragpipe"
    namespace_from_strategy: bool = True
    namespace: str | None = None
    cloud: str = "aws"
    region: str = "us-east-1"
    allow_shrink: bool = False

    @field_validator("index")
    @classmethod
    def _valid_index_name(cls, name: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]{1,45}", name):
            raise ValueError(f"index name {name!r} must be 1 to 45 lowercase letters, digits or hyphens")
        return name

    @model_validator(mode="after")
    def _fixed_namespace(self) -> "VectorStoreConfig":
        if not self.namespace_from_strategy and not self.namespace:
            raise ValueError("namespace is required when namespace_from_strategy is false")
        return self


class RerankConfig(_Model):
    model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"
    device: Literal["auto", "cuda", "cpu"] = "cpu"
    batch_size: int = Field(32, ge=1)


class RetrievalConfig(_Model):
    k: int = Field(20, ge=1)  # chunks searched
    max_sources: int = Field(5, ge=1)  # passages kept
    filter: dict[str, str] = {}  # metadata every chunk must match
    mode: Literal["dense", "hybrid"] = "dense"  # hybrid adds BM25 keyword search
    rerank: RerankConfig | None = None


class LLMConfig(_Model):
    model: str = Field(min_length=1)  # no default: the user picks the Gemini model
    temperature: float = Field(0.1, ge=0, le=2)
    max_output_tokens: int = Field(4096, ge=1)  # newer models count thinking in it
    thinking_level: Literal["low", "medium", "high"] | None = None  # None: not sent
    max_retries: int = Field(5, ge=0)  # after 429, 5xx and network errors
    daily_request_cap: int = Field(300, ge=0)  # requests sent per UTC day, retries included


class EvaluationConfig(_Model):
    benchmarks: list[Path] = Field(min_length=1)  # LegalBench-RAG JSON files
    corpus_root: Path  # the folder their file_path values start from
    answer_sample: int = Field(50, ge=1)
    seed: int = 7
    judge_model: str | None = None


class Config(_Model):
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    crawling: CrawlingConfig = Field(default_factory=CrawlingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    output_dir: Path = Path("data")
    observability: ObservabilityConfig | None = None
    embedding: EmbeddingConfig | None = None
    vector_store: VectorStoreConfig | None = None
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    evaluation: EvaluationConfig | None = None
    llm: LLMConfig | None = None

    @model_validator(mode="after")
    def _index_blocks(self) -> "Config":
        if (self.embedding is None) != (self.vector_store is None):
            raise ValueError("embedding and vector_store must be set together")
        return self


def apply_overrides(data: dict, overrides: Sequence[str]) -> dict:
    """Apply ``a.b.c=value`` overrides; values are parsed as YAML."""
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        *parents, leaf = key.split(".")
        node = data
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                child = {}
                node[part] = child
            node = child
        node[leaf] = yaml.safe_load(raw)
    return data


def load_config(path: Path, overrides: Sequence[str] = (), strategy: str | None = None) -> Config:
    data = yaml.safe_load(Path(path).read_text()) or {}
    if strategy is not None:
        chunking = data.setdefault("chunking", {})
        if chunking.get("strategy", "recursive") != strategy:
            chunking["strategy"] = strategy
            chunking.pop("params", None)
    data = apply_overrides(data, overrides)
    return Config.model_validate(data)
