"""Reorder candidate chunks with a cross-encoder, which reads question and chunk together.

torch and sentence-transformers are imported only when the model is loaded.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Callable

from langchain_core.documents import Document

from ragpipe.config import RerankConfig
from ragpipe.embedding.embedders import _is_cuda_oom, _release_gpu_memory

log = logging.getLogger(__name__)


def _resolve_device(setting: str) -> str:
    """Turn ``auto``/``cuda``/``cpu`` into the device to use."""
    if setting == "cpu":
        return "cpu"
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if setting == "cuda":
        raise ValueError("retrieval.rerank.device is 'cuda' but CUDA is not available; "
                         "use 'auto' or 'cpu'")
    return "cpu"


def _load_model(cfg: RerankConfig, device: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ValueError("reranking needs sentence_transformers: "
                         "pip install -e '.[index]'") from None
    try:
        return CrossEncoder(cfg.model, device=device)
    except (OSError, ValueError) as exc:  # a wrong name or folder, or no network to download
        raise ValueError(f"cannot load the reranker model {cfg.model!r}: {exc}") from exc


class Reranker:
    """Loads its model on first use. After a CUDA out-of-memory error it stays on the CPU."""

    def __init__(self, cfg: RerankConfig):
        self.cfg = cfg
        self.device: str | None = None
        self._model: Any = None
        self._warned_long = False

    def load(self) -> None:
        self._run(lambda model: None)

    def _run(self, call: Callable[[Any], Any]) -> Any:
        if self.device is None:
            self.device = _resolve_device(self.cfg.device)
        try:
            if self._model is None:
                self._model = _load_model(self.cfg, self.device)
            return call(self._model)
        except Exception as exc:
            if self.device == "cpu" or not _is_cuda_oom(exc):
                raise
        # Outside the except block, so the traceback no longer holds the GPU model.
        self._model = None
        self.device = "cpu"
        _release_gpu_memory()
        log.warning("the GPU ran out of memory; reranking continues on the CPU")
        return self._run(call)

    def _check_length(self, model: Any, pairs: list[tuple[str, str]]) -> None:
        """The model silently cuts off a long pair, so say so, once."""
        if self._warned_long:
            return
        # sentence-transformers renamed max_length to max_seq_length.
        limit = (getattr(model, "max_seq_length", None) or getattr(model, "max_length", None)
                 or model.tokenizer.model_max_length)
        for question, text in pairs:
            tokens = model.tokenizer(question, text, truncation=False, verbose=False)
            if len(tokens["input_ids"]) > limit:
                self._warned_long = True
                log.warning("a question and chunk are over the reranker's limit of %d tokens, "
                            "so the text is cut off; further cases are not reported", limit)
                return

    def rerank(self, question: str, docs: list[Document]) -> list[tuple[Document, float]]:
        """``docs`` with the model's scores, best first. Scores are not similarities."""
        if not docs:
            return []
        pairs = [(question, doc.page_content) for doc in docs]

        def predict(model: Any) -> list[float]:
            self._check_length(model, pairs)
            return [float(score) for score in
                    model.predict(pairs, batch_size=self.cfg.batch_size, show_progress_bar=False)]

        scores = self._run(predict)
        if not all(map(math.isfinite, scores)):
            raise ValueError(f"the reranker {self.cfg.model!r} gave a score that is not a finite "
                             "number")
        return sorted(zip(docs, scores),
                      key=lambda pair: (-pair[1], pair[0].metadata["chunk_id"]))
