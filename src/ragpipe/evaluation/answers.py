"""Score answers against labelled questions, as a Langfuse experiment when tracing is on.

Each question is answered by ``ask`` and graded by ``judge``, two at a time. The results are
collected here and do not depend on Langfuse: if it cannot be reached, the questions are
asked without it and the report is the same, without trace ids.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import threading
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, as_completed
from contextvars import copy_context
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableLambda
from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config
from ragpipe.evaluation.judge import judge
from ragpipe.evaluation.legalbench import EvalItem, read_documents
from ragpipe.evaluation.retrieval import METRICS, score_retrieval, with_retries
from ragpipe.io import make_id
from ragpipe.observability import Tracer, scrub
from ragpipe.query.generate import (STOP, USAGE_FILE, AnswerError, CapError, QAResult,
                                    RequestFailed, public_source)
from ragpipe.query.graph import ask
from ragpipe.query.retrieve import Searcher, Source
from ragpipe.query.usage import UsageLog

log = logging.getLogger(__name__)

DATASET = "ragpipe-legalbench"
EXPERIMENT = "ragpipe answers"
CONCURRENCY = 2  # low, to stay under Gemini's rate limits
STOP_AFTER = 3  # failures of Gemini or the index in a row, after which the run gives up
CALLS_PER_ITEM = 2  # the answer and the verdict; a refusal takes one fewer, a retry one more
SCORES = (*METRICS, "cited", "citation_hits_gold", "refused", "faithful", "correctness")
INTERRUPTED = "interrupted"


# Choosing the questions


def sample_items(items: list[EvalItem], n: int, seed: int) -> list[EvalItem]:
    """``n`` questions, taken from each benchmark in turn, in an order fixed by ``seed``.

    The order of ``items`` does not matter, no question is asked twice, and a larger ``n``
    adds to a smaller one.
    """
    if n <= 0:
        raise ValueError(f"the sample must hold at least 1 question, not {n}")
    groups: dict[str, list[EvalItem]] = {}
    for item in items:
        groups.setdefault(item.benchmark, []).append(item)
    queues = [iter(sorted(groups[name], key=lambda item: (make_id(str(seed), item.id), item.id,
                                                          item.question)))
              for name in sorted(groups)]
    chosen: list[EvalItem] = []
    asked: set[str] = set()
    ids: set[str] = set()
    while queues and len(chosen) < n:
        for queue in list(queues):
            for item in queue:  # the next one not yet asked
                question = " ".join(item.question.split()).casefold()
                if question not in asked and item.id not in ids:
                    asked.add(question)
                    ids.add(item.id)
                    chosen.append(item)
                    break
            else:
                queues.remove(queue)
            if len(chosen) == n:
                break
    return chosen


def check_cap(cfg: Config, questions: int) -> None:
    """Refuse a run that cannot fit in what is left of today's cap, before anything starts."""
    needed = CALLS_PER_ITEM * questions
    remaining = UsageLog(cfg.output_dir / USAGE_FILE, cfg.llm.daily_request_cap).remaining()
    if needed > remaining:
        raise ValueError(
            f"{questions} questions need {needed} Gemini requests (an answer and a verdict "
            f"each, before any retry), and {remaining} remain today under llm.daily_request_cap "
            f"({cfg.llm.daily_request_cap}); use a smaller --limit or raise the cap")


# What the run was


def git_commit() -> str | None:
    """The commit of the ragpipe source in use, or None."""
    here = Path(__file__).resolve()

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(here.parent), *args], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()

    try:
        git("ls-files", "--error-unmatch", here.name)  # not a repository around an install
        return git("rev-parse", "HEAD") or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_run_name() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"answers-{stamp}-{uuid4().hex[:6]}"


def run_metadata(cfg: Config) -> dict[str, Any]:
    return {
        "git_commit": git_commit(),
        "chunking": cfg.chunking.model_dump(mode="json"),
        "retrieval": cfg.retrieval.model_dump(mode="json"),
        "search_mode": cfg.retrieval.mode,
        "embedding_model": cfg.embedding.model,
        "reranker": cfg.retrieval.rerank.model if cfg.retrieval.rerank else None,
        "answer_model": cfg.llm.model,
        "judge_model": judge_model(cfg),
    }


def judge_model(cfg: Config) -> str:
    return (cfg.evaluation and cfg.evaluation.judge_model) or cfg.llm.model


# One question


class IndexMismatch(ValueError):
    pass


class _Searcher(Searcher):
    """For two questions at once: one search or reranking at a time, because the embedder,
    the reranker and the stores are not known to be safe to share. Network errors are retried
    as in ``eval retrieval``. The passages of each question are kept for the report."""

    def __init__(self, cfg: Config, store: VectorStore):
        super().__init__(cfg, store)
        self._lock = threading.Lock()
        self._texts = {d.metadata["source"]: d.page_content for d in read_documents(cfg)}
        self.found = threading.local()

    def search(self, question: str) -> list[tuple[Document, float]]:
        def attempt() -> list[tuple[Document, float]]:
            with self._lock:
                return Searcher.search(self, question)

        try:
            return with_retries(attempt)
        except ValueError:
            raise
        except Exception as exc:
            raise _SearchFailed(f"search failed with {type(exc).__name__}: {exc}") from None

    def rerank(self, question, candidates):
        with self._lock:
            return Searcher.rerank(self, question, candidates)

    def sources(self, candidates) -> list[Source]:
        found = super().sources(candidates)
        # As in eval retrieval: the scores compare positions. Checked before Gemini is asked.
        for source in found:
            text = self._texts.get(source.source)
            start = source.start_index
            if text is not None and text[start:start + len(source.text)] != source.text:
                raise IndexMismatch(f"the index does not match documents.jsonl at "
                                    f"{source.source}; run `ragpipe chunk` and "
                                    "`ragpipe index` again")
        self.found.sources = found
        return found

    def is_known(self, source: str) -> bool:
        return source in self._texts


class _SearchFailed(RuntimeError):
    pass


def _record(item: EvalItem) -> dict:
    return {"id": item.id, "benchmark": item.benchmark, "question": item.question,
            "answer": None, "refused": None, "passages": [],
            "labelled": [{"source": s.source, "start": s.start, "end": s.end, "text": s.text}
                         for s in item.spans],
            "scores": {}, "verdict": None, "error": None, "trace_id": None}


def _passages(sources: list[Source], cited: list[Source]) -> list[dict]:
    return [{"n": n, "title": s.title, "source": s.source, "start_index": s.start_index,
             "text": s.text, "score": s.score, "cited": s in cited}
            for n, s in enumerate(sources, 1)]


class _Run:
    """The questions of one run, each evaluated once, and why the run stopped if it did."""

    def __init__(self, cfg: Config, searcher: _Searcher, llm: BaseChatModel,
                 judge_llm: BaseChatModel, callbacks: list,
                 progress: Callable[[int, int], None] | None, total: int):
        self.cfg, self.searcher, self.llm, self.judge_llm = cfg, searcher, llm, judge_llm
        self.callbacks, self.progress, self.total = callbacks, progress, total
        self.records: dict[str, dict] = {}
        self.stopped: str | None = None
        self.interrupted = threading.Event()
        self.setup_error: ValueError | None = None
        self.known = self.passages = 0
        self._failures = 0  # in a row
        self._done = 0
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self.pool = ThreadPoolExecutor(CONCURRENCY, thread_name_prefix="ragpipe-eval")

    def submit(self, item: EvalItem, trace_id: str | None = None) -> Future:
        """Start a question, once; asking again gives the same future."""
        with self._lock:
            if item.id not in self._futures:
                context = copy_context()  # tracing follows the question into its thread
                self._futures[item.id] = self.pool.submit(context.run, self._evaluate, item,
                                                          trace_id)
            return self._futures[item.id]

    def _stop(self, reason: str) -> None:
        with self._lock:
            self.stopped = self.stopped or reason

    def _evaluate(self, item: EvalItem, trace_id: str | None) -> dict:
        record = _record(item)
        record["trace_id"] = trace_id
        with self._lock:
            self.records[item.id] = record
        if self.stopped or self.interrupted.is_set():
            record["error"] = f"not run: {self.stopped or INTERRUPTED}"
            return record
        STOP.set(self.interrupted)  # in this question's copy of the context
        self.searcher.found.sources = None
        outage = False
        stage = "answer"
        try:
            result = ask(item.question, self.cfg, self.callbacks, searcher=self.searcher,
                         llm=self.llm)
            self._answered(record, item, result)
            stage = "judge"
            self._judged(record, item, result)
        except CapError as exc:
            record["error"] = f"{stage}: {exc}"
            self._stop(str(exc))
        except IndexMismatch as exc:
            record["error"] = str(exc)
            self.setup_error = exc
            self._stop(str(exc))
        except (RequestFailed, _SearchFailed) as exc:
            record["error"] = f"{stage}: {exc}"
            outage = True
        except AnswerError as exc:
            record["error"] = f"{stage}: {exc}"
        except ValueError as exc:  # the setup: every other question would fail the same way
            record["error"] = f"{stage}: {exc}"
            self.setup_error = exc
            self._stop(str(exc))
        except Exception as exc:
            record["error"] = f"{stage}: {type(exc).__name__}: {exc}"
            outage = True
        if record["error"]:
            record["error"] = scrub(record["error"])
        if record["answer"] is None and self.searcher.found.sources is not None:
            # Search worked and the answer did not: the passages still say something.
            found = self.searcher.found.sources
            record["passages"] = _passages(found, [])
            record["scores"] = score_retrieval(found, item)
        with self._lock:
            found = self.searcher.found.sources or []
            self.passages += len(found)
            self.known += sum(self.searcher.is_known(s.source) for s in found)
            self._failures = self._failures + 1 if outage else 0
            if self._failures >= STOP_AFTER:
                self.stopped = self.stopped or (
                    f"{STOP_AFTER} questions in a row got no reply from Gemini or the index; "
                    f"the last: {record['error']}")
            self._done += 1
            done = self._done
        if self.progress:
            self.progress(done, self.total)
        return record

    def _answered(self, record: dict, item: EvalItem, result: QAResult) -> None:
        record.update(answer=result.answer, refused=result.refused,
                      passages=_passages(result.sources, result.citations))
        record["scores"] = {
            **score_retrieval(result.sources, item),
            "cited": 1.0 if result.citations else 0.0,
            "citation_hits_gold": score_retrieval(result.citations, item)["hit"],
            "refused": 1.0 if result.refused else 0.0,
        }

    def _judged(self, record: dict, item: EvalItem, result: QAResult) -> None:
        if result.refused:  # every sampled question has an answer, so this one is wrong
            record["scores"].update(faithful=None, correctness=0)
            return
        usage = UsageLog(self.cfg.output_dir / USAGE_FILE, self.cfg.llm.daily_request_cap)
        verdict = RunnableLambda(lambda _: judge(
            item.question, result.answer, result.sources, [s.text for s in item.spans],
            self.judge_llm, settings=self.cfg.llm, usage=usage)
        ).invoke(None, config={"callbacks": list(self.callbacks), "run_name": "judge"})
        record["verdict"] = verdict.model_dump()
        record["scores"].update(faithful=1.0 if verdict.faithful else 0.0,
                                correctness=verdict.correctness)


# Averages


def _average(records: list[dict]) -> dict[str, dict]:
    """Each score over the scored questions that have it, with how many those are."""
    out = {}
    for name in SCORES:
        values = [r["scores"][name] for r in records
                  if not r["error"] and r["scores"].get(name) is not None]
        out[name] = {"value": sum(values) / len(values) if values else None,
                     "items": len(values)}
    return out


def failed_thresholds(report: dict, min_faithful: float | None,
                      min_correct: float | None) -> list[str]:
    """One line for each threshold that is not met. With nothing to average, it is not met."""
    problems = []
    for option, name, minimum in (("--min-faithful", "faithful", min_faithful),
                                  ("--min-correct", "correctness", min_correct)):
        if minimum is None:
            continue
        value = report["averages"]["overall"][name]["value"]
        if value is None:
            problems.append(f"{option} {minimum}: there is no {name} score to compare with it")
        elif value < minimum:
            problems.append(f"{option} {minimum}: the average {name} is {value:.3f}")
    return problems


# Langfuse


def _upload(client: Any, items: list[EvalItem], capture: bool) -> list | None:
    """The experiment's data: the dataset items of these questions, or, when content may not
    be sent, their ids only. None when Langfuse cannot take them."""
    if not capture:
        return [{"input": {"item_id": item.id}, "metadata": {"benchmark": item.benchmark}}
                for item in items]
    try:
        try:
            client.create_dataset(name=DATASET,
                                  description="LegalBench questions and their labelled text")
        except Exception as exc:  # it may exist already; a real problem shows below
            log.debug("create_dataset: %s", type(exc).__name__)
        ids = [f"{DATASET}-{item.id}" for item in items]
        for identifier, item in zip(ids, items):
            # The same id every time, so that another run replaces the item and adds none.
            client.create_dataset_item(
                dataset_name=DATASET, id=identifier,
                input={"question": scrub(item.question)},
                expected_output={"labelled": [scrub(s.text) for s in item.spans]},
                metadata={"benchmark": item.benchmark,
                          "files": [public_source(s.source) for s in item.spans]})
        held = {entry.id: entry for entry in client.get_dataset(DATASET).items}
        return [held[identifier] for identifier in ids if identifier in held]
    except Exception as exc:
        log.warning("cannot upload the dataset to Langfuse (%s); evaluating without an "
                    "experiment", type(exc).__name__)
        return None


def _item_id(entry: Any) -> str:
    if isinstance(entry, dict):
        return entry["input"]["item_id"]
    return entry.id.removeprefix(f"{DATASET}-")


def _experiment(client: Any, run: _Run, items: list[EvalItem], name: str,
                metadata: dict, capture: bool) -> str | None:
    """Run the questions as a Langfuse experiment and return its address. A failure is only
    a warning: whatever the experiment did not ask is asked afterwards."""
    data = _upload(client, items, capture)
    if not data:
        return None
    by_id = {item.id: item for item in items}

    async def task(*, item: Any, **_: Any) -> dict:
        identifier = _item_id(item)
        record = await asyncio.wrap_future(
            run.submit(by_id[identifier], client.get_current_trace_id()))
        return {"item_id": identifier, "answer": record["answer"], "error": record["error"],
                "passages": [{"n": p["n"], "source": public_source(p["source"]),
                              "text": p["text"]} for p in record["passages"]]}

    def scores(*, output: dict, **_: Any) -> list[dict]:
        record = run.records[output["item_id"]]
        if record["error"]:
            return []
        out = []
        for score, value in record["scores"].items():
            if value is None:
                continue
            entry = {"name": score, "value": value}
            if capture and record["verdict"] and score in ("faithful", "correctness"):
                entry["comment"] = scrub(record["verdict"]["reason"])  # scores are not masked
            out.append(entry)
        return out

    def averages(**_: Any) -> list[dict]:
        records = list(run.records.values())
        failed = sum(1 for r in records if r["error"])
        out = [{"name": f"avg_{score}", "value": average["value"],
                "comment": f"over {average['items']} of {len(items)} questions"}
               for score, average in _average(records).items() if average["value"] is not None]
        return [*out, {"name": "scored_items", "value": len(records) - failed},
                {"name": "failed_items", "value": failed}]

    try:
        result = client.run_experiment(
            name=EXPERIMENT, run_name=name, data=data, task=task, evaluators=[scores],
            run_evaluators=[averages], max_concurrency=CONCURRENCY,
            metadata={key: value if isinstance(value, str) else json.dumps(value)
                      for key, value in metadata.items()})
        return result.experiment_url
    except Exception as exc:
        log.warning("the Langfuse experiment failed (%s); any remaining question is asked "
                    "without it", type(exc).__name__)
        return None


# The run


def evaluate_answers(cfg: Config, store: VectorStore, items: list[EvalItem], *,
                     llm: BaseChatModel, judge_llm: BaseChatModel,
                     run_name: str | None = None, tracer: Tracer | None = None,
                     progress: Callable[[int, int], None] | None = None) -> dict:
    """Answer and grade every item, and return the report.

    A question that fails is listed with its reason and left out of the averages. When the
    cap, an outage or Ctrl+C stops the run, the report holds what was finished. Raises
    ``ValueError`` only when the setup is wrong and nothing was scored.
    """
    if not items:
        raise ValueError("there is no question to evaluate")
    tracer = tracer or Tracer()
    searcher = _Searcher(cfg, store)
    searcher.load()  # before two threads use it
    name = run_name or new_run_name()
    metadata = run_metadata(cfg)
    capture = cfg.observability is None or cfg.observability.capture_content
    run = _Run(cfg, searcher, llm, judge_llm, tracer.callbacks, progress, len(items))
    url = None
    try:
        if tracer.client is not None:
            url = _experiment(tracer.client, run, items, name, metadata, capture)
        for future in as_completed([run.submit(item) for item in items]):
            future.result()
    except (KeyboardInterrupt, asyncio.CancelledError, CancelledError):
        run.interrupted.set()
        run.stopped = run.stopped or INTERRUPTED
    finally:
        try:
            # The questions under way finish their current request, and are kept.
            run.pool.shutdown(wait=True, cancel_futures=True)
        except KeyboardInterrupt:  # pressed again
            run.interrupted.set()

    records = []
    for item in items:
        record = run.records.get(item.id) or _record(item)
        if not record["error"] and "correctness" not in record["scores"]:  # never finished
            record["error"] = f"not run: {run.stopped or INTERRUPTED}"
        records.append(record)
    scored = sum(1 for r in records if not r["error"])

    if not scored and run.setup_error is not None:
        raise ValueError(str(run.setup_error))
    if scored == len(records):  # all zeros from a wrong filter would look like a result
        if not run.passages:
            raise ValueError("search found no passage for any question; check "
                             "retrieval.filter, and that the index is up to date")
        if not run.known:
            raise ValueError("no passage found is from a file in documents.jsonl; run "
                             "`ragpipe index` with this config")

    benchmarks = list(dict.fromkeys(r["benchmark"] for r in records))
    return {
        "kind": "answers",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_name": name,
        **metadata,
        "seed": cfg.evaluation.seed,
        # for `eval review`, which takes no config
        "observability": cfg.observability and cfg.observability.model_dump(mode="json"),
        "benchmarks": benchmarks,
        "counts": {"selected": len(records), "scored": scored, "failed": len(records) - scored},
        "complete": scored == len(records),
        "stopped": run.stopped,
        "langfuse_url": url,
        "averages": {
            "overall": _average(records),
            "benchmarks": {b: _average([r for r in records if r["benchmark"] == b])
                           for b in benchmarks},
        },
        "questions": records,
    }
