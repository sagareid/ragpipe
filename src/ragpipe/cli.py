"""ragpipe command line: ingest, crawl, chunk, run."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
import yaml
from dotenv import find_dotenv, load_dotenv
from pydantic import ValidationError

from ragpipe.config import load_config
from ragpipe.graph.builder import run_pipeline
from ragpipe.graph.nodes import FAILING_STAGES
from ragpipe.observability import tracing

app = typer.Typer(help="RAG pipeline: ingest files, crawl the web, chunk documents.", no_args_is_help=True)

ConfigOpt = typer.Option(..., "--config", "-c", help="Path to the YAML config.")
SetOpt = typer.Option(None, "--set", help="Override a config value, e.g. chunking.params.chunk_size=500 (repeatable).")
StrategyOpt = typer.Option(None, "--strategy", help="Chunking strategy: recursive or small_to_big.")


def _execute(command: str, config: Path, overrides: list[str] | None, stages: list[str],
             strategy: str | None = None, resume: str | None = None) -> None:
    # search from the working directory, not from where ragpipe is installed
    load_dotenv(find_dotenv(usecwd=True), override=False)
    try:
        cfg = load_config(config, overrides or [], strategy=strategy)
        with tracing(cfg, f"ragpipe {command}", ["cli", command]) as tracer:
            state = run_pipeline(cfg, stages, run_id=resume, resume=resume is not None,
                                 callbacks=tracer.callbacks)
    except ValidationError as exc:
        typer.echo(f"Invalid config:\n{exc}")
        raise typer.Exit(2)
    except yaml.YAMLError as exc:
        typer.echo(f"Config is not valid YAML:\n{exc}")
        raise typer.Exit(2)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}")
        raise typer.Exit(2)

    for key, value in state.get("counts", {}).items():
        typer.echo(f"{key}: {value}")
    for key in ("documents_path", "chunks_path", "parents_path"):
        if state.get(key):
            typer.echo(f"{key}: {state[key]}")
    typer.echo(f"run_id: {state['run_id']}")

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
    """Ingest + crawl + chunk in one go."""
    _execute("run", config, set_, ["ingest", "crawl", "chunk"], strategy=strategy, resume=resume)
