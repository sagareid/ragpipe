"""ragpipe command line: ingest, crawl, chunk, run, index, search, ask, eval, demo."""

from __future__ import annotations

import os
import shlex
import sys
import traceback
import unicodedata
from contextlib import contextmanager, nullcontext
from enum import Enum
from pathlib import Path
from typing import Iterator, Optional
from uuid import uuid4

import typer
import yaml
from dotenv import find_dotenv, load_dotenv
from pydantic import ValidationError

from ragpipe.config import Config, RerankConfig, load_config
from ragpipe.graph.builder import ApprovalPending, run_pipeline, stored_run
from ragpipe.graph.nodes import FAILING_STAGES, leaks_secret
from ragpipe.lock import BusyError, output_locks
from ragpipe.observability import scrub, tracing
from ragpipe.runs import recorded_run

# Local variables can hold keys, so tracebacks must not show them.
app = typer.Typer(help="RAG pipeline: ingest files, crawl the web, chunk, index, search and ask them.",
                  no_args_is_help=True, pretty_exceptions_show_locals=False)
eval_app = typer.Typer(help="Measure quality against labelled questions.", no_args_is_help=True,
                       pretty_exceptions_show_locals=False)
app.add_typer(eval_app, name="eval")

ConfigOpt = typer.Option(..., "--config", "-c", help="Path to the YAML config.")
SetOpt = typer.Option(None, "--set", help="Override a config value, e.g. chunking.params.chunk_size=500 (repeatable).")
StrategyOpt = typer.Option(None, "--strategy", help="Chunking strategy: recursive or small_to_big.")


class SearchMode(str, Enum):
    dense = "dense"
    hybrid = "hybrid"


SearchOpt = typer.Option(None, "--search", help="Override retrieval.mode: dense, or hybrid with keyword search.")
RerankOpt = typer.Option(None, "--rerank/--no-rerank", help="Turn reranking on or off, whatever the config says.")


def _search_options(cfg: Config, mode: SearchMode | None, rerank: bool | None) -> None:
    """Apply --search and --rerank/--no-rerank; an option left out keeps the config's value."""
    if mode is not None:
        cfg.retrieval.mode = mode.value
    if rerank is False:
        cfg.retrieval.rerank = None
    elif rerank and cfg.retrieval.rerank is None:
        cfg.retrieval.rerank = RerankConfig()


def _is_terminal() -> bool:
    return sys.stdin is not None and sys.stdin.isatty()


def _ask_approval(pause: dict) -> bool:
    return typer.confirm(f"Namespace {pause['namespace']!r} would shrink from {pause['recorded']} "
                         f"to {pause['new']} chunks, deleting vectors. Continue?", default=False)


def _load_env() -> None:
    # search from the working directory, not from where ragpipe is installed
    load_dotenv(find_dotenv(usecwd=True), override=False)


@contextmanager
def _reported_errors() -> Iterator[None]:
    """One message and exit code for each kind of failure, without key values."""
    try:
        yield
    except typer.Exit:  # already reported
        raise
    except ValidationError as exc:
        typer.echo(scrub(f"Invalid config:\n{exc}"))
        raise typer.Exit(2)
    except yaml.YAMLError as exc:
        typer.echo(scrub(f"Config is not valid YAML:\n{exc}"))
        raise typer.Exit(2)
    except BusyError as exc:
        typer.echo(f"Error: {exc}")
        raise typer.Exit(3)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(scrub(f"Error: {exc}"))
        raise typer.Exit(2)
    except typer.Abort:
        raise
    except Exception as exc:
        details = "".join(traceback.format_exception(exc))
        if not leaks_secret(details):
            raise
        typer.echo(scrub(details), err=True)
        raise typer.Exit(1)


def _execute(command: str, config: Path, overrides: list[str] | None, stages: list[str],
             strategy: str | None = None, resume: str | None = None,
             approve_count: int | None = None) -> None:
    _load_env()
    run_id = resume or uuid4().hex
    with _reported_errors():
        cfg = load_config(config, overrides or [], strategy=strategy)
        if command == "run" and cfg.vector_store is not None:
            stages = [*stages, "index"]
        # A resumed run executes its stored config and stages, so check and lock those.
        running = cfg
        if resume is not None:
            stored = stored_run(cfg.output_dir, resume)
            if stored is None:
                raise ValueError(f"no run with id {resume!r} in "
                                 f"{cfg.output_dir / 'checkpoints.sqlite'}")
            running, stages = Config.model_validate(stored["config"]), stored.get("stages", [])
        approve = None
        if "index" in stages:
            from ragpipe.indexing.stores import check_index_ready

            check_index_ready(running)
            # With a count given, nobody is asked.
            approve = _ask_approval if approve_count is None and _is_terminal() else None
        with output_locks(cfg.output_dir, running.output_dir):
            recording = (recorded_run(running.output_dir, run_id,
                                      lambda: stored_run(cfg.output_dir, run_id) or {})
                         if command in ("run", "index") else nullcontext())
            with recording as record:
                # Inside the record, so that it sees the exit code each failure gets.
                with _reported_errors():
                    try:
                        typer.echo(f"run_id: {run_id}")  # first, so a crashed run can be resumed
                        with tracing(cfg, f"ragpipe {command}", ["cli", command]) as tracer:
                            state = run_pipeline(
                                cfg, stages, run_id=run_id, resume=resume is not None,
                                callbacks=tracer.callbacks, approve=approve,
                                approved_count=approve_count)
                    except ApprovalPending as exc:
                        typer.echo(f"Error: {exc}; nothing was changed. "
                                   "Resume it in a terminal to answer.")
                        raise typer.Exit(1)
                    except typer.Abort:  # end of input or Ctrl+C at the approval prompt
                        # The same --set options, or the run may be looked for in another
                        # output_dir. They are validated against the strategy, so that has to
                        # be the same too.
                        later = shlex.join(
                            ["ragpipe", "run", "-c", str(config),
                             *(["--strategy", strategy] if strategy is not None else []),
                             *(arg for item in overrides or [] for arg in ("--set", item)),
                             "--resume", run_id])
                        typer.echo(scrub("\nNo answer, so nothing was deleted. "
                                         f"To answer later: {later}"))
                        raise typer.Exit(1)
                    if record is not None:
                        record.report(state)
                    _show(state)


def _show(state: dict) -> None:
    """Print a finished run; exit 1 if a step failed."""
    for key, value in state.get("counts", {}).items():
        typer.echo(f"{key}: {value}")
    for key in ("documents_path", "chunks_path", "parents_path"):
        if state.get(key):
            typer.echo(f"{key}: {state[key]}")

    errors = state.get("errors", [])
    for stage in dict.fromkeys(e["stage"] for e in errors):
        typer.echo(f"\n{stage} warnings/errors:")
        for e in errors:
            if e["stage"] == stage:
                typer.echo(f"  - {e['message']}")
    if any(e["stage"] in FAILING_STAGES for e in errors):
        raise typer.Exit(1)


@app.command()
def ingest(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt) -> None:
    """Load local files into documents.jsonl."""
    _execute("ingest", config, set_, ["ingest"])


@app.command()
def crawl(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt) -> None:
    """Crawl the configured web seeds/sitemaps into documents.jsonl."""
    _execute("crawl", config, set_, ["crawl"])


@app.command()
def chunk(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
          strategy: Optional[str] = StrategyOpt) -> None:
    """Chunk the existing documents.jsonl with the chosen strategy."""
    _execute("chunk", config, set_, ["chunk"], strategy=strategy)


@app.command()
def run(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
        strategy: Optional[str] = StrategyOpt,
        resume: Optional[str] = typer.Option(None, "--resume", help="Resume a failed run by its run_id.")) -> None:
    """Ingest + crawl + chunk in one go, then index if the config has a vector_store."""
    _execute("run", config, set_, ["ingest", "crawl", "chunk"], strategy=strategy, resume=resume)


@app.command()
def index(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
          approve_count: Optional[int] = typer.Option(
              None, "--approve-count", min=1,
              help="Accept a large deletion that leaves exactly this many chunks. "
                   "Never asks.")) -> None:
    """Sync the existing chunks.jsonl to the vector store. Does not ingest, crawl or chunk."""
    _execute("index", config, set_, ["index"], approve_count=approve_count)


PREVIEW_CHARS = 200


def _printable(text: str) -> str:
    """One line without control or format characters, which a terminal could act on."""
    text = " ".join(text.split())
    return "".join(c for c in text if not unicodedata.category(c).startswith("C"))


def _printable_lines(text: str) -> list[str]:
    """Like ``_printable``, but keeping the line breaks and the spacing within a line."""
    return ["".join(c for c in line.replace("\t", " ")
                    if not unicodedata.category(c).startswith("C"))
            for line in text.splitlines()]


@app.command()
def search(question: str = typer.Argument(..., help="What to look for."), config: Path = ConfigOpt,
           set_: Optional[list[str]] = SetOpt, strategy: Optional[str] = StrategyOpt,
           search_mode: Optional[SearchMode] = SearchOpt,
           rerank: Optional[bool] = RerankOpt) -> None:
    """Show the passages in the index that best match QUESTION."""
    _load_env()
    with _reported_errors():
        from ragpipe.query.retrieve import Searcher, check_question, open_store

        cfg = load_config(config, set_ or [], strategy=strategy)
        _search_options(cfg, search_mode, rerank)
        check_question(question)
        searcher = Searcher(cfg, open_store(cfg))
        sources = searcher.sources(searcher.rerank(question, searcher.search(question)))

    if not sources:
        typer.echo("No passages found. Check retrieval.filter, and that the index is up to date.")
    else:
        typer.echo(f"Scores: {_printable(searcher.score_kind)}; higher is better.")
    for number, found in enumerate(sources, 1):
        preview = _printable(found.text)
        if len(preview) > PREVIEW_CHARS:
            preview = preview[:PREVIEW_CHARS] + "..."
        typer.echo(f"{number}. {_printable(found.title)}  (score {found.score:.3f})")
        typer.echo(f"   {_printable(found.source)}")
        typer.echo(f"   {preview}")


@app.command()
def ask(question: str = typer.Argument(..., help="The question to answer."),
        config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
        strategy: Optional[str] = StrategyOpt,
        search_mode: Optional[SearchMode] = SearchOpt,
        rerank: Optional[bool] = RerankOpt) -> None:
    """Answer QUESTION from the index with Gemini, citing the passages used."""
    _load_env()
    with _reported_errors():
        from ragpipe.indexing.stores import check_index_ready
        from ragpipe.query.generate import AnswerError, check_ask_ready
        from ragpipe.query.graph import ask as answer
        from ragpipe.query.retrieve import check_question

        cfg = load_config(config, set_ or [], strategy=strategy)
        _search_options(cfg, search_mode, rerank)
        check_question(question)
        check_ask_ready(cfg)
        check_index_ready(cfg)
        try:
            with tracing(cfg, "ragpipe ask", ["cli", "ask"]) as tracer:
                result = answer(question, cfg, callbacks=tracer.callbacks)
        except AnswerError as exc:
            typer.echo(f"Error: {_printable(scrub(str(exc)))}")
            raise typer.Exit(1)

    typer.echo("\n".join(_printable_lines(result.answer)))
    if not result.sources:
        typer.echo("No passages found. Check retrieval.filter, and that the index is up to date.")
    elif not result.refused and not result.citations:
        typer.echo("\nNote: this answer cites none of the sources, so it is not backed by them.")
    elif result.citations:
        typer.echo("")
        for cited in result.citations:
            typer.echo(f"[{result.sources.index(cited) + 1}] {_printable(cited.title)}")
            typer.echo(f"    {_printable(cited.source)}")


PROGRESS_EVERY = 50
SKIPPED_SHOWN = 10


def _progress(done: int, total: int) -> None:
    if done % PROGRESS_EVERY == 0 or done == total:
        typer.echo(f"searched {done}/{total} questions")


def _scores(name: str, items: int, scores: dict) -> str:
    values = "  ".join(f"{key} {scores[key]:.3f}" for key in ("recall", "precision", "hit", "mrr"))
    return f"{name} ({items}): {values}"


@eval_app.command("retrieval")
def eval_retrieval(
        config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
        strategy: Optional[str] = StrategyOpt,
        limit: Optional[int] = typer.Option(
            None, "--limit", min=1,
            help="Score a fixed sample of this many questions, from all benchmarks."),
        search_mode: Optional[SearchMode] = SearchOpt,
        rerank: Optional[bool] = RerankOpt) -> None:
    """Score search on labelled questions, with no LLM. Reads the index only."""
    _load_env()
    with _reported_errors():
        from ragpipe.evaluation.legalbench import load_items
        from ragpipe.evaluation.retrieval import (EvaluationStopped, evaluate, open_index,
                                                  write_report)
        from ragpipe.indexing.stores import check_index_ready

        cfg = load_config(config, set_ or [], strategy=strategy)
        _search_options(cfg, search_mode, rerank)
        check_index_ready(cfg)
        items, skipped = load_items(cfg)  # before the model, so that bad input fails fast
        try:
            store = open_index(cfg)
            report = evaluate(cfg, store, items, skipped, limit=limit, progress=_progress)
        except EvaluationStopped as exc:
            typer.echo(f"Error: {exc}")
            raise typer.Exit(1)
        path = write_report(report, cfg.output_dir)

    if limit is not None:
        typer.echo(f"\nThis run was limited to {limit} of {report['questions_scorable']} questions.")
    typer.echo("")
    typer.echo(f"search: {report['search_mode']}")
    typer.echo(f"reranker: {_printable(report['reranker'] or 'none')}")
    typer.echo(f"median seconds per question: {report['median_seconds_per_question']:.3f}")
    typer.echo(_scores("overall", report["items"], report["averages"]["overall"]))
    for name, scores in report["averages"]["benchmarks"].items():
        typer.echo(_scores(name, scores["items"], scores))
    typer.echo(f"skipped: {len(skipped)}")
    for reason in skipped[:SKIPPED_SHOWN]:
        typer.echo(f"  - {_printable(reason)}")
    if len(skipped) > SKIPPED_SHOWN:
        typer.echo(f"  ... and {len(skipped) - SKIPPED_SHOWN} more, listed in the report")
    typer.echo(f"report: {path}")


def _answered(done: int, total: int) -> None:
    typer.echo(f"evaluated {done}/{total} questions")


def _answer_scores(name: str, averages: dict) -> str:
    return f"{name}: " + "  ".join(
        f"{score} {'-' if entry['value'] is None else format(entry['value'], '.3f')} "
        f"({entry['items']})" for score, entry in averages.items())


@eval_app.command("answers")
def eval_answers(
        config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
        strategy: Optional[str] = StrategyOpt,
        limit: Optional[int] = typer.Option(
            None, "--limit", min=1,
            help="Evaluate this many questions instead of evaluation.answer_sample."),
        name: Optional[str] = typer.Option(None, "--name", help="Name of the run."),
        search_mode: Optional[SearchMode] = SearchOpt,
        rerank: Optional[bool] = RerankOpt,
        min_faithful: Optional[float] = typer.Option(
            None, "--min-faithful", help="Fail below this average faithfulness, 0 to 1."),
        min_correct: Optional[float] = typer.Option(
            None, "--min-correct", help="Fail below this average correctness, 0 to 2.")) -> None:
    """Answer labelled questions with Gemini and grade the answers. Costs Gemini requests."""
    _load_env()
    with _reported_errors():
        from ragpipe.evaluation.answers import (check_cap, evaluate_answers,
                                                failed_thresholds, judge_model, sample_items)
        from ragpipe.evaluation.legalbench import load_items
        from ragpipe.evaluation.retrieval import EvaluationStopped, open_index, write_report
        from ragpipe.indexing.stores import check_index_ready
        from ragpipe.query.generate import build_llm, check_ask_ready

        for option, value, highest in (("--min-faithful", min_faithful, 1),
                                       ("--min-correct", min_correct, 2)):
            if value is not None and not 0 <= value <= highest:  # also refuses nan
                raise ValueError(f"{option} must be between 0 and {highest}, not {value}")
        cfg = load_config(config, set_ or [], strategy=strategy)
        _search_options(cfg, search_mode, rerank)
        check_ask_ready(cfg)
        check_index_ready(cfg)
        items, skipped = load_items(cfg)
        sample = sample_items(items, limit or cfg.evaluation.answer_sample, cfg.evaluation.seed)
        if not sample:
            first = f"; the first reason: {skipped[0]}" if skipped else ""
            raise ValueError(f"there is no question to evaluate ({len(skipped)} skipped{first})")
        check_cap(cfg, len(sample))  # before any model is loaded or anything is sent
        llm = build_llm(cfg.llm)
        judge_llm = build_llm(cfg.llm, model=judge_model(cfg))
        try:
            with tracing(cfg, "ragpipe eval answers", ["cli", "eval"]) as tracer:
                report = evaluate_answers(cfg, open_index(cfg), sample, llm=llm,
                                          judge_llm=judge_llm, run_name=name, tracer=tracer,
                                          progress=_answered)
                report.update(limit=limit, questions_scorable=len(items), skipped=len(skipped),
                              skipped_reasons=skipped,
                              thresholds={"min_faithful": min_faithful,
                                          "min_correct": min_correct})
                path = write_report(report, cfg.output_dir, "answers")  # before the flush
        except EvaluationStopped as exc:
            typer.echo(f"Error: {exc}")
            raise typer.Exit(1)

    counts = report["counts"]
    typer.echo(f"\nrun: {_printable(report['run_name'])}")
    typer.echo(f"search: {report['search_mode']}")
    typer.echo(f"reranker: {_printable(report['reranker'] or 'none')}")
    typer.echo(f"{counts['scored']} scored, {counts['failed']} failed, "
               f"of {counts['selected']} questions")
    if report["stopped"]:
        typer.echo(f"The run stopped early: {_printable(report['stopped'])}")
    typer.echo("Averages over scored questions, with how many each covers:")
    typer.echo(_answer_scores("overall", report["averages"]["overall"]))
    for benchmark, averages in report["averages"]["benchmarks"].items():
        typer.echo(_answer_scores(benchmark, averages))
    failed = [record for record in report["questions"] if record["error"]]
    if failed:
        typer.echo("failed:")
    for record in failed:
        typer.echo(f"  - {_printable(record['question'])}: {_printable(record['error'])}")
    if skipped:
        typer.echo(f"skipped: {len(skipped)} questions could not be used, listed in the report")
    if report["langfuse_url"]:
        typer.echo(f"Langfuse: {_printable(report['langfuse_url'])}")
    typer.echo(f"report: {path}")
    problems = failed_thresholds(report, min_faithful, min_correct)
    for problem in problems:
        typer.echo(f"Below threshold {problem}")
    if failed or problems:
        raise typer.Exit(1)


@app.command()
def demo(config: Path = ConfigOpt, set_: Optional[list[str]] = SetOpt,
         strategy: Optional[str] = StrategyOpt,
         search_mode: Optional[SearchMode] = SearchOpt,
         rerank: Optional[bool] = RerankOpt,
         update_config: Optional[list[Path]] = typer.Option(
             None, "--update-config",
             help="A config the Update tab can run (repeatable). Default: the --config one."),
         port: Optional[int] = typer.Option(None, "--port", min=1, max=65535,
                                            help="Port on 127.0.0.1. Default: 8501."),
         save_examples: bool = typer.Option(
             False, "--save-examples",
             help="Ask about 5 example questions, save the answers for the page, and exit. "
                  "Costs Gemini requests."),
         question: Optional[list[str]] = typer.Option(
             None, "--question",
             help="With --save-examples: ask this instead of benchmark questions (repeatable).")
         ) -> None:
    """Open the demo page on 127.0.0.1: ask, compare searches, see results, update the index."""
    _load_env()
    with _reported_errors():
        from ragpipe.demo import data, streamlit_command

        cfg = load_config(config, set_ or [], strategy=strategy)
        _search_options(cfg, search_mode, rerank)
        updates = update_config or [config]
        for path in updates:
            load_config(path)  # before the page starts
        if save_examples:
            from ragpipe.query.generate import AnswerError

            try:
                data.save_examples(cfg, data.EXAMPLES_FILE, question or [],
                                   echo=lambda line: typer.echo(_printable(line)))
            except (AnswerError, data.CannotSave) as exc:
                typer.echo(f"Error: {_printable(scrub(str(exc)))}; "
                           f"{data.EXAMPLES_FILE} was not changed")
                raise typer.Exit(1)
            return
        if question:
            raise ValueError("--question only goes with --save-examples")
        if not data._installed("streamlit"):
            raise ValueError("the demo page needs streamlit: pip install -e '.[demo]'")
        arguments = streamlit_command({
            "config": str(config), "set": set_ or [], "strategy": strategy,
            "search": search_mode.value if search_mode else None, "rerank": rerank,
            "update_configs": [str(path) for path in updates]}, port)

    typer.echo("Serving on 127.0.0.1 only; Ctrl+C stops the page.")
    sys.stdout.flush()
    # Replaces this process, so Ctrl+C and signals reach the server itself.
    os.execv(arguments[0], arguments)


if __name__ == "__main__":
    app()
