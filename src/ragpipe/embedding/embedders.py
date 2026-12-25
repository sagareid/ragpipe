"""Embedding models, registered by the provider name used in config.

torch and sentence-transformers are imported only when a model is built.
"""

from __future__ import annotations

import gc
import sys
from typing import Any, Callable

from langchain_core.embeddings import Embeddings

from ragpipe.config import EmbeddingConfig


def resolve_device(setting: str) -> str:
    """Turn ``auto``/``cuda``/``cpu`` into the device to use."""
    if setting == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if setting == "cuda":
        raise ValueError("embedding.device is 'cuda' but CUDA is not available; use 'auto' or 'cpu'")
    return "cpu"


def _is_cuda_oom(exc: Exception) -> bool:
    torch = sys.modules.get("torch")  # not loaded means it cannot be a torch error
    return torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError)


def _release_gpu_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class CpuFallbackEmbeddings(Embeddings):
    """Run on ``device``; after a CUDA out-of-memory error, rebuild on CPU and stay there."""

    def __init__(self, build: Callable[[str], Embeddings], device: str):
        self._build = build
        self.device = device
        self._model: Embeddings | None = None
        self._run(lambda model: None)  # load now; loading can run out of memory too

    def _run(self, call: Callable[[Embeddings], Any]) -> Any:
        try:
            if self._model is None:
                self._model = self._build(self.device)
            return call(self._model)
        except Exception as exc:
            if self.device == "cpu" or not _is_cuda_oom(exc):
                raise
        # Outside the except block, so the traceback no longer holds the GPU model.
        self._model = None
        self.device = "cpu"
        _release_gpu_memory()
        return self._run(call)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._run(lambda model: model.embed_documents(texts))

    def embed_query(self, text: str) -> list[float]:
        return self._run(lambda model: model.embed_query(text))


def _load_huggingface(cfg: EmbeddingConfig, device: str) -> Embeddings:
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings

    encode = {"normalize_embeddings": True, "batch_size": cfg.batch_size}
    model = HuggingFaceEmbeddings(
        model_name=cfg.model,
        model_kwargs={
            "device": device,
            "model_kwargs": {"dtype": torch.float16 if device == "cuda" else torch.float32},
        },
        # An empty prompt stops a model's default prompt being applied to documents.
        encode_kwargs={**encode, "prompt": ""},
        # Non-empty query_encode_kwargs replace encode_kwargs, so repeat the shared settings.
        query_encode_kwargs=dict(encode),
    )
    client = model._client
    client.max_seq_length = cfg.max_seq_length
    if "query" in client.prompts:
        model.query_encode_kwargs["prompt_name"] = "query"
    else:
        model.query_encode_kwargs["prompt"] = ""
    return model


def _huggingface(cfg: EmbeddingConfig) -> Embeddings:
    return CpuFallbackEmbeddings(lambda device: _load_huggingface(cfg, device),
                                 resolve_device(cfg.device))


EMBEDDERS: dict[str, Callable[[EmbeddingConfig], Embeddings]] = {"huggingface": _huggingface}


def build_embedder(cfg: EmbeddingConfig) -> Embeddings:
    return EMBEDDERS[cfg.provider](cfg)
