"""Score search against labelled passages by overlapping characters, with no LLM."""

from __future__ import annotations

import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config
from ragpipe.evaluation.legalbench import EvalItem, read_documents
from ragpipe.graph.nodes import is_network_error
from ragpipe.io import make_id
from ragpipe.observability import scrub
from ragpipe.query.retrieve import Searcher, Source, open_store

METRICS = ("recall", "precision", "hit", "mrr")
ATTEMPTS = 4  # one try and three retries after network errors
_sleep = time.sleep
_clock = time.perf_counter


class EvaluationStopped(Exception):
    """A question could not be searched, so there is no complete result to report."""


Spans = dict[str, list[tuple[int, int]]]  # source -> [(start, end)]


def _merged(ranges: Iterable[tuple[str, int, int]]) -> Spans:
    """Per source, ranges that neither overlap nor touch, so no character counts twice."""
    out: Spans = {}
    for source, start, end in sorted(ranges):
        kept = out.setdefault(source, [])
        if kept and start <= kept[-1][1]:
            kept[-1] = (kept[-1][0], max(end, kept[-1][1]))
        else:
            kept.append((start, end))
    return out


def _length(spans: Spans) -> int:
    return sum(end - start for ranges in spans.values() for start, end in ranges)


def _overlap(first: Spans, second: Spans) -> int:
    return sum(max(0, min(end, other_end) - max(start, other_start))
               for source, ranges in first.items() for start, end in ranges
               for other_start, other_end in second.get(source, []))


def score_retrieval(sources: list[Source], item: EvalItem) -> dict[str, float]:
    """``recall`` and ``precision`` over characters; ``hit``; ``mrr`` of the first hit."""
    gold = _merged((span.source, span.start, span.end) for span in item.spans)
    ranges = [(s.source, s.start_index, s.start_index + len(s.text)) for s in sources]
    found = _merged(ranges)
    shared = _overlap(found, gold)
    first = next((rank for rank, (source, start, end) in enumerate(ranges, 1)
                  if _overlap({source: [(start, end)]}, gold)), None)
    return {"recall": shared / _length(gold) if gold else 0.0,
            "precision": shared / _length(found) if found else 0.0,
            "hit": 1.0 if shared else 0.0,
            "mrr": 1.0 / first if first else 0.0}


def limit_items(items: list[EvalItem], n: int, seed: int) -> list[EvalItem]:
    """``n`` questions, taken from each benchmark in turn, in an order fixed by ``seed``.

    The choice depends on nothing else, so two chunking strategies are compared on the same
    questions, and a larger ``n`` adds to a smaller one.
    """
    groups: dict[str, list[EvalItem]] = {}
    for item in items:
        groups.setdefault(item.benchmark, []).append(item)
    queues = [sorted(group, key=lambda item: make_id(str(seed), item.id))
              for group in groups.values()]
    turns = [queue[turn] for turn in range(max(map(len, queues), default=0))
             for queue in queues if turn < len(queue)]
    chosen = {item.id for item in turns[:n]}
    return [item for item in items if item.id in chosen]


def with_retries(action: Callable[[], Any]) -> Any:
    """Run ``action``, again after a short wait if the network failed."""
    for attempt in range(1, ATTEMPTS):
        try:
            return action()
        except Exception as exc:
            if not is_network_error(exc):
                raise
        _sleep(2 ** (attempt - 1))
    return action()


def open_index(cfg: Config) -> VectorStore:
    """``open_store``, once, with retries; a network that stays down is a clear error."""
    try:
        return with_retries(lambda: open_store(cfg))
    except Exception as exc:
        if not is_network_error(exc):
            raise
        raise EvaluationStopped(scrub(f"cannot open the index, and no report was written: "
                                      f"{type(exc).__name__}: {exc}")) from None


def _search(question: str, searcher: Searcher) -> tuple[list[Source], float]:
    """The passages, and the seconds the successful try took."""
    def attempt() -> tuple[list[Source], float]:
        started = _clock()
        found = searcher.sources(searcher.rerank(question, searcher.search(question)))
        return found, _clock() - started

    return with_retries(attempt)


def _check_index_matches(found: list[Source], texts: dict[str, str]) -> None:
    """The scores compare positions, so the index must hold the text that was labelled."""
    for source in found:
        text = texts.get(source.source)
        start = source.start_index
        if text is not None and text[start:start + len(source.text)] != source.text:
            raise ValueError(f"the index does not match documents.jsonl at {source.source}; "
                             "run `ragpipe chunk` and `ragpipe index` again")


def _average(scores: list[dict[str, float]]) -> dict[str, float]:
    return {name: sum(s[name] for s in scores) / len(scores) for name in METRICS}


def evaluate(cfg: Config, store: VectorStore, items: list[EvalItem], skipped: list[str],
             limit: int | None = None,
             progress: Callable[[int, int], None] | None = None) -> dict:
    """Search every question and return the report. All questions are scored, or it raises."""
    total = len(items)
    if limit is not None:
        items = limit_items(items, limit, cfg.evaluation.seed)
    if not items:
        first = f"; the first reason: {skipped[0]}" if skipped else ""
        raise ValueError(f"there is no question to score ({len(skipped)} skipped{first})")
    texts = {d.metadata["source"]: d.page_content for d in read_documents(cfg)}

    searcher = Searcher(cfg, store)
    searcher.load()  # outside the timing, and a setup problem keeps its own message

    questions, passages, known, seconds = [], 0, 0, []
    for number, item in enumerate(items, 1):
        try:
            found, took = _search(item.question, searcher)
        except ValueError:  # a problem with the setup, reported as the other commands do
            raise
        except Exception as exc:
            raise EvaluationStopped(scrub(
                f"the evaluation stopped at question {number} of {len(items)}, and no report "
                f"was written: {type(exc).__name__}: {exc}")) from None
        seconds.append(took)
        _check_index_matches(found, texts)
        passages += len(found)
        known += sum(source.source in texts for source in found)
        questions.append({"id": item.id, "benchmark": item.benchmark, "question": item.question,
                          "scores": score_retrieval(found, item)})
        if progress:
            progress(number, len(items))

    # All zeros from a wrong filter or another copy of the corpus would look like a result.
    if not passages:
        raise ValueError("search found no passage for any question; check retrieval.filter, "
                         "and that the index is up to date")
    if not known:
        raise ValueError("no passage found is from a file in documents.jsonl; run "
                         "`ragpipe index` with this config")

    benchmarks = list(dict.fromkeys(q["benchmark"] for q in questions))
    by_benchmark = {name: [q["scores"] for q in questions if q["benchmark"] == name]
                    for name in benchmarks}
    store_settings = cfg.vector_store
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmarks": benchmarks,
        "items": len(questions),
        "questions_scorable": total,
        "skipped": len(skipped),
        "skipped_reasons": skipped,
        "limit": limit,
        "limited": limit is not None,
        "seed": cfg.evaluation.seed,
        "chunking": cfg.chunking.model_dump(mode="json"),
        "retrieval": cfg.retrieval.model_dump(mode="json"),
        "search_mode": cfg.retrieval.mode,
        "reranker": cfg.retrieval.rerank.model if cfg.retrieval.rerank else None,
        "median_seconds_per_question": statistics.median(seconds),
        "namespace": (cfg.chunking.strategy if store_settings.namespace_from_strategy
                      else store_settings.namespace),
        "embedding_model": cfg.embedding.model,
        "vector_store": {"provider": store_settings.provider, "index": store_settings.index},
        "averages": {
            "overall": _average([q["scores"] for q in questions]),
            "benchmarks": {name: {"items": len(scores), **_average(scores)}
                           for name, scores in by_benchmark.items()},
        },
        "questions": questions,
    }


def write_report(report: dict, out_dir: Path, kind: str = "retrieval") -> Path:
    """Write ``{out_dir}/eval/<kind>-<timestamp>.json``, whole or not at all."""
    folder = Path(out_dir) / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path, number = folder / f"{kind}-{stamp}.json", 1
    while path.exists():
        number += 1
        path = folder / f"{kind}-{stamp}-{number}.json"
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temporary.write_text(scrub(json.dumps(report, ensure_ascii=False, indent=2)),
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
