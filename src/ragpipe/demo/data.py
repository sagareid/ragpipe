"""What the demo page shows: search setups, saved reports, example answers, shared models.

No streamlit here, so that the command line can use it without the demo extra.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import threading
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import Callable, Iterable, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from ragpipe.config import Config, LLMConfig, RerankConfig
from ragpipe.embedding.embedders import EMBEDDERS
from ragpipe.observability import scrub, tracing
from ragpipe.query.retrieve import Searcher, Source, open_store
from ragpipe.runs import read_status

# name -> (retrieval.mode, rerank)
SETUPS = {"dense": ("dense", False), "dense+rerank": ("dense", True),
          "hybrid": ("hybrid", False), "hybrid+rerank": ("hybrid", True)}
EXAMPLES_FILE = Path("docs") / "demo" / "saved_answers.json"  # under the working directory
EXAMPLE_COUNT = 5
RETRIEVAL_METRICS = ("recall", "precision", "hit", "mrr")
ANSWER_METRICS = ("faithful", "correctness", "cited", "citation_hits_gold", "refused",
                  "recall", "precision", "hit", "mrr")
DASH = "—"


def command(*args: str, options: dict | None = None) -> str:
    """A ``ragpipe`` command for the user to copy, with the page's config options."""
    options = options or {}
    words = ["ragpipe", *args]
    if options.get("config"):
        words += ["-c", options["config"]]
    if options.get("strategy"):
        words += ["--strategy", options["strategy"]]
    for item in options.get("set") or []:
        words += ["--set", item]
    return scrub(shlex.join(words))


# Search setups


def _installed(package: str) -> bool:
    try:
        return find_spec(package) is not None
    except (ValueError, ModuleNotFoundError):  # a module blocked in sys.modules
        return False


def setup_problem(name: str) -> str | None:
    """Why the setup cannot run on this machine, or None."""
    mode, rerank = SETUPS[name]
    if mode == "hybrid" and not _installed("rank_bm25"):
        return "hybrid search needs rank_bm25: pip install -e '.[index]'"
    if rerank and not _installed("sentence_transformers"):
        return "reranking needs sentence_transformers: pip install -e '.[index]'"
    return None


def setup_name(mode: str, rerank: bool) -> str:
    return f"{mode}+rerank" if rerank else mode


def with_retrieval(cfg: Config, mode: str, rerank: bool) -> Config:
    """A copy of ``cfg`` that searches this way. The reranker's settings are the config's."""
    changed = cfg.model_copy(deep=True)
    changed.retrieval.mode = mode
    changed.retrieval.rerank = (changed.retrieval.rerank or RerankConfig()) if rerank else None
    return changed


def compare(question: str, cfg: Config, store: VectorStore, *,
            setups: Sequence[str] = tuple(SETUPS),
            make_searcher: Callable[[Config, VectorStore], Searcher] = Searcher,
            ) -> dict[str, list[Source]]:
    """The passages each search setup finds. No LLM is used.

    Scores mean different things in different setups; see ``Searcher.score_kind``.
    """
    found: dict[str, list[Source]] = {}
    candidates: dict[str, list] = {}
    reranker = None
    for name in setups:
        mode, rerank = SETUPS[name]
        searcher = make_searcher(with_retrieval(cfg, mode, rerank), store)
        if mode not in candidates:
            candidates[mode] = searcher.search(question)
        if rerank:
            if reranker is not None and searcher._reranker is None:
                searcher._reranker = reranker  # loaded once for both
            found[name] = searcher.sources(searcher.rerank(question, candidates[mode]))
            reranker = searcher._reranker
        else:
            found[name] = searcher.sources(candidates[mode])
    return found


# The model named on the page

MODELS_URL = "https://ai.google.dev/gemini-api/docs/models"


def model_name(typed: str) -> str | None:
    """The model id in ``typed``, without spaces around it or a ``models/`` prefix, which the
    library adds itself. Empty when nothing is typed, None when it cannot be a model id."""
    text = typed.strip()
    if not text:
        return ""
    name = text.removeprefix("models/")
    # A key pasted into the wrong field must not be sent as a model name, nor logged.
    if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or ".." in name
            or scrub(name) != name):
        return None
    return name


def with_model(cfg: Config, model: str) -> Config:
    """A copy of ``cfg`` that asks ``model``. Without an ``llm`` block, the other llm
    settings take their defaults."""
    llm = (LLMConfig(model=model) if cfg.llm is None
           else cfg.llm.model_copy(update={"model": model}))
    return cfg.model_copy(update={"llm": llm})


# Models shared by every browser session

# One search or reranking at a time: the embedder, the reranker and the stores are not known
# to be safe to share.
MODEL_LOCK = threading.RLock()
_OPEN_LOCK = threading.Lock()


class LockedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings):
        self.inner = inner

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        with MODEL_LOCK:
            return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        with MODEL_LOCK:
            return self.inner.embed_query(text)


class LockedSearcher(Searcher):
    def search(self, question: str):
        with MODEL_LOCK:
            return super().search(question)

    def rerank(self, question, candidates):
        with MODEL_LOCK:
            return super().rerank(question, candidates)


class AskingSearcher(Searcher):
    """Searches with a shared searcher's store, keyword index and reranker, under ``cfg``,
    whose ``llm`` block is this question's. ``cfg`` must search as the shared one does."""

    def __init__(self, shared: Searcher, cfg: Config):
        super().__init__(cfg, shared.store)
        self._shared = shared

    def search(self, question: str):
        return self._shared.search(question)

    def rerank(self, question, candidates):
        return self._shared.rerank(question, candidates)


def open_shared_store(cfg: Config, embedder: Callable[..., Embeddings]) -> VectorStore:
    """``open_store``, taking its embedding model from ``embedder(settings, build)``.

    ``open_store`` builds a model each time, and the page reopens the store after every
    update; the model must be loaded once.
    """
    if cfg.embedding is None:
        return open_store(cfg)  # which says what is missing
    with _OPEN_LOCK:
        provider = cfg.embedding.provider
        original = EMBEDDERS[provider]
        EMBEDDERS[provider] = lambda settings: embedder(settings, original)
        try:
            with MODEL_LOCK:  # no search while the store is replaced
                if cfg.vector_store is not None and cfg.vector_store.provider == "chroma":
                    _forget_chroma()
                return open_store(cfg)
        finally:
            EMBEDDERS[provider] = original


def _forget_chroma() -> None:
    """Chroma keeps each database it has opened in memory, and would not see what an update in
    another process wrote. Pinecone is asked every time and needs none of this."""
    if _installed("chromadb"):
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()


def update_stamp(out_dirs: Iterable[Path]) -> tuple:
    """Changes when an update of one of these folders starts or finishes."""
    stamp = []
    for folder in out_dirs:
        status = read_status(folder)
        stamp.append((str(folder), status and status.run_id, status and status.finished_at))
    return tuple(stamp)


# Reports


def report_folders(out_dirs: Iterable[Path]) -> list[Path]:
    """The ``eval`` folders of these output folders and of the folders beside them, so that
    data/legalbench also finds data/legalbench_recursive."""
    folders: dict[Path, Path] = {}
    for out in map(Path, out_dirs):
        try:
            beside = sorted(p for p in out.parent.iterdir() if p.is_dir())
        except OSError:
            beside = []
        for folder in [out, *beside]:
            if (folder / "eval").is_dir():
                folders.setdefault((folder / "eval").resolve(), folder / "eval")
    return list(folders.values())


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _well_formed(report: dict) -> bool:
    """Whether the page can show it. Raises for some shapes; both mean damaged."""
    datetime.fromisoformat(report["created_at"]).timestamp()
    overall = report["averages"]["overall"]
    if report["kind"] == "retrieval":
        averages = all(_number(overall[m]) or overall[m] is None for m in RETRIEVAL_METRICS)
        counted = _number(report["items"])
    else:
        averages = all((_number(e["value"]) or e["value"] is None) and _number(e["items"])
                       for e in overall.values())
        counted = _number(report["counts"]["failed"])
    return bool(averages and counted
                and isinstance(report["chunking"]["strategy"], str)
                and isinstance(report["chunking"]["params"], dict)
                and isinstance(report["search_mode"], str)
                and isinstance(report["reranker"], (str, type(None)))
                and isinstance(report["retrieval"], dict)
                and all(isinstance(q["id"], str) and isinstance(q["scores"], dict)
                        and isinstance(q["question"], str) for q in report["questions"]))


def read_reports(eval_dir: Path) -> list[dict]:
    """Every readable retrieval and answers report, with its ``kind`` and ``path``."""
    reports = []
    for path in sorted(Path(eval_dir).glob("*.json")):
        kind = path.name.partition("-")[0]
        if kind not in ("retrieval", "answers"):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if report.get("kind", kind) != kind:
                continue
            report["kind"], report["path"] = kind, str(path)
            if _well_formed(report):
                reports.append(report)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError,
                OverflowError):
            continue
    return reports


def _settings(report: dict) -> list:
    """The settings that change what is retrieved, apart from the setup's own."""
    return [report["retrieval"].get(name) for name in ("k", "max_sources", "filter")]


def _chunking(report: dict) -> dict:
    """A report made before ``chunking.title_in_chunks`` existed had it off."""
    return {"title_in_chunks": False, **report["chunking"]}


def _setup_key(report: dict) -> str:
    return json.dumps([report["kind"], _chunking(report), report["search_mode"],
                       report["reranker"], _settings(report), report.get("embedding_model"),
                       report.get("answer_model"), report.get("judge_model")],
                      sort_keys=True)


def _created(report: dict) -> float:
    return datetime.fromisoformat(report["created_at"]).timestamp()


def newest_per_setup(reports: Iterable[dict]) -> list[dict]:
    """A setup is the kind, the chunking strategy and settings, the search mode, the
    reranker, what is retrieved, and the models."""
    newest: dict[str, dict] = {}
    for report in sorted(reports, key=_created):
        newest[_setup_key(report)] = report
    return list(newest.values())


def load_reports(eval_dir: Path) -> list[dict]:
    """The newest report per setup; ``report["kind"]`` is ``retrieval`` or ``answers``."""
    return newest_per_setup(read_reports(eval_dir))


def _sample(report: dict) -> tuple:
    return (sorted(report.get("benchmarks") or []), sorted(q["id"] for q in report["questions"]))


def _average_text(value: float | None, count: int) -> str:
    return f"{DASH if value is None else format(value, '.3f')} ({count})"


def _chunking_text(chunking: dict) -> str:
    params = ", ".join(f"{key}={value}" for key, value in chunking["params"].items()
                       if value is not None)
    return f"{chunking['strategy']} ({params}; {chunking.get('length_fn', 'chars')})"


def report_rows(reports: Iterable[dict], kind: str) -> list[dict]:
    """One row per report of ``kind``. Averages are text with their count, ``—`` for none.

    ``comparable`` compares each report with the one that has the most questions (the newest
    of those).
    """
    chosen = [r for r in reports if r["kind"] == kind]
    if not chosen:
        return []
    reference = max(chosen, key=lambda r: (len(r["questions"]), _created(r)))
    rows = []
    for report in chosen:
        reasons = []
        if _sample(report) != _sample(reference):
            reasons.append("other questions")
        if _settings(report) != _settings(reference):
            reasons.append("other k, max_sources or filter")
        failed = report["counts"]["failed"] if kind == "answers" else 0
        if failed:
            reasons.append(f"{failed} questions failed")
        reranker = report["reranker"]
        row = {
            "search": report["search_mode"] + (f" + {reranker.split('/')[-1]}" if reranker else ""),
            "chunking": _chunking_text(report["chunking"]),
            "folder": Path(report["path"]).parent.parent.name,
            "questions": len(report["questions"]),
            "comparable": f"no: {'; '.join(reasons)}" if reasons else "yes",
        }
        overall = report["averages"]["overall"]
        if kind == "retrieval":
            for metric in RETRIEVAL_METRICS:
                row[metric] = _average_text(overall[metric],
                                            0 if overall[metric] is None else report["items"])
        else:
            row["failed"] = failed
            row["answer model"] = str(report.get("answer_model"))
            for metric in ANSWER_METRICS:
                entry = overall.get(metric) or {"value": None, "items": 0}
                row[metric] = _average_text(entry["value"], entry["items"])
        row["date"] = report["created_at"][:16].replace("T", " ")
        rows.append(row)
    return rows


def showcase(dense: dict, other: dict) -> list[str]:
    """Ids of the questions that ``other`` answers (``hit`` 1) and ``dense`` misses."""
    hits = {q["id"]: q["scores"].get("hit") for q in other["questions"] if not q.get("error")}
    return [q["id"] for q in dense["questions"]
            if not q.get("error") and q["scores"].get("hit") == 0 and hits.get(q["id"]) == 1]


# Saved example answers


def _is_example(example: dict) -> bool:
    texts = ("question", "model", "date", "answer")
    return (all(isinstance(example[name], str) for name in texts)
            and isinstance(example["setup"]["mode"], str)
            and isinstance(example["refused"], bool)
            and all(isinstance(n, int) for n in example["citations"])
            and all(isinstance(p["n"], int) and isinstance(p["cited"], bool)
                    and all(isinstance(p[name], str) for name in ("title", "source", "text"))
                    for p in example["passages"]))


def load_examples(path: Path) -> dict:
    """The saved file. Raises ``OSError`` if unreadable and ``ValueError`` if damaged."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(saved["showcase_note"], str) and all(map(_is_example, saved["examples"])):
            return saved
    except (KeyError, TypeError, AttributeError, RecursionError):
        pass
    raise ValueError(f"{path} is damaged")


class CannotSave(RuntimeError):
    """The daily cap does not leave room for the example questions."""


def _showcase_pick(cfg: Config) -> tuple[str | None, str | None, str]:
    """(question id, setup, note) from the retrieval reports of this chunking and filter."""
    reports = newest_per_setup(
        r for folder in report_folders([cfg.output_dir]) for r in read_reports(folder))
    ours = [cfg.retrieval.k, cfg.retrieval.max_sources, cfg.retrieval.filter]
    chunking = cfg.chunking.model_dump(mode="json")
    found: dict[str, dict] = {}
    for report in sorted(reports, key=_created):
        if (report["kind"] == "retrieval" and _chunking(report) == chunking
                and _settings(report) == ours):
            found[setup_name(report["search_mode"], bool(report["reranker"]))] = report
    others = [name for name in ("hybrid", "hybrid+rerank", "dense+rerank")
              if name in found and not setup_problem(name)]
    if "dense" not in found or not others:
        return None, None, ("No retrieval report of dense search and another setup with these "
                            "settings, so no question was picked to show a difference.")
    for name in others:
        ids = showcase(found["dense"], found[name])
        if ids:
            return ids[0], name, (f"The first question is one that {name} search finds and "
                                  "dense search misses, in the retrieval reports.")
    return None, None, (f"Dense search misses no question that {', '.join(others)} finds, in "
                        "the retrieval reports, so these are ordinary results.")


def example_questions(cfg: Config, given: Sequence[str] = ()) -> tuple[list[tuple], str]:
    """``[(question, setup name, is the showcase one)]`` and a note about the showcase."""
    own = setup_name(cfg.retrieval.mode, cfg.retrieval.rerank is not None)
    if given:
        return [(q, own, False) for q in given], "These questions were chosen by hand."
    if cfg.evaluation is None:
        raise ValueError("the config has no evaluation block to take questions from; give "
                         "them with --question (repeatable)")
    from ragpipe.evaluation.answers import sample_items
    from ragpipe.evaluation.legalbench import load_items

    items = load_items(cfg)[0]
    if not items:
        raise ValueError("the evaluation benchmarks hold no usable question")
    picked_id, picked_setup, note = _showcase_pick(cfg)
    picked = next((item for item in items if item.id == picked_id), None)
    chosen = [(picked.question, picked_setup, True)] if picked else []
    if picked_id and not picked:
        note = "The question picked from the reports is not in the benchmarks any more."
    for item in sample_items(items, EXAMPLE_COUNT + 1, cfg.evaluation.seed):
        if len(chosen) < EXAMPLE_COUNT and (not picked or item.question != picked.question):
            chosen.append((item.question, own, False))
    return chosen, note


def save_examples(cfg: Config, path: Path, given: Sequence[str] = (),
                  echo: Callable[[str], None] = print) -> None:
    """Ask the example questions and replace ``path``, only when every one was answered."""
    from ragpipe.indexing.stores import check_index_ready
    from ragpipe.query.generate import USAGE_FILE, check_ask_ready, public_source
    from ragpipe.query.graph import ask
    from ragpipe.query.retrieve import check_question
    from ragpipe.query.usage import UsageLog

    check_ask_ready(cfg)
    check_index_ready(cfg)
    questions, note = example_questions(cfg, given)
    for question, name, _ in questions:
        check_question(question)
        check_ask_ready(with_retrieval(cfg, *SETUPS[name]))
    remaining = UsageLog(cfg.output_dir / USAGE_FILE, cfg.llm.daily_request_cap).remaining()
    echo(f"This sends {len(questions)} Gemini requests, more only if one is retried; "
         f"{remaining} remain today.")
    if len(questions) > remaining:
        raise CannotSave(f"{len(questions)} requests are needed and {remaining} remain today "
                         "under llm.daily_request_cap; nothing was sent")

    store = open_store(cfg)
    searchers: dict[str, Searcher] = {}
    examples = []
    with tracing(cfg, "ragpipe demo examples", ["cli", "demo"]) as tracer:
        for number, (question, name, is_showcase) in enumerate(questions, 1):
            setup = with_retrieval(cfg, *SETUPS[name])
            if name not in searchers:
                searchers[name] = Searcher(setup, store)
                searchers[name]._reranker = next(
                    (s._reranker for s in searchers.values() if s._reranker), None)
            result = ask(question, setup, tracer.callbacks, searcher=searchers[name])
            cited = [result.sources.index(source) + 1 for source in result.citations]
            examples.append({
                "question": question,
                "setup": {"mode": setup.retrieval.mode,
                          "rerank": (setup.retrieval.rerank.model
                                     if setup.retrieval.rerank else None),
                          "strategy": setup.chunking.strategy},
                "model": cfg.llm.model,
                "date": datetime.now(timezone.utc).date().isoformat(),
                "answer": result.answer,
                "refused": result.refused,
                "showcase": is_showcase,
                "citations": cited,
                "passages": [{"n": n, "title": s.title, "source": public_source(s.source),
                              "text": s.text, "cited": n in cited}
                             for n, s in enumerate(result.sources, 1)],
            })
            echo(f"answered {number}/{len(questions)}")

    saved = {"saved_at": datetime.now(timezone.utc).isoformat(), "showcase_note": note,
             "examples": examples}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(scrub(json.dumps(saved, ensure_ascii=False, indent=2)) + "\n",
                             encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    echo(note)
    echo(f"saved: {path}")
