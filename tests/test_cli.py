# tests/test_cli.py
import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from langchain_core.documents import Document
from test_graph import documents, index_backend  # noqa: F401  (index_backend is a fixture)
from test_rerank import plain_model
from typer.testing import CliRunner

from ragpipe import cli
from ragpipe.chunking import strategies
from ragpipe.cli import app
from ragpipe.config import load_config
from ragpipe.indexing import stores
from ragpipe.io import read_jsonl
from ragpipe.lock import BusyError, output_lock
from ragpipe.runs import RunStatus, read_status, write_status

runner = CliRunner()

def cfg_file(tmp_path, corpus, strategy="recursive"):
    p = tmp_path / "c.yaml"
    p.write_text(f"ingestion: {{paths: ['{corpus}']}}\nchunking: {{strategy: {strategy}}}\noutput_dir: '{tmp_path / 'data'}'\n")
    return p

def test_run_with_broken_file_exits_zero(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 0, r.output
    assert "chunks:" in r.output and "broken.pdf" in r.output and "run_id:" in r.output

def test_chunk_switch_strategy(tmp_path, corpus):
    c = str(cfg_file(tmp_path, corpus))
    runner.invoke(app, ["ingest", "-c", c])
    r = runner.invoke(app, ["chunk", "-c", c, "--strategy", "small_to_big"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "data" / "parents.jsonl").exists()

def test_set_override(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus)), "--set", "chunking.params.chunk_size=120",
                            "--set", "chunking.params.chunk_overlap=10"])
    assert r.exit_code == 0, r.output
    assert max(len(d.page_content) for d in read_jsonl(tmp_path / "data" / "chunks.jsonl")) <= 120

def test_cli_bad_strategy(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus)), "--strategy", "nope"])
    assert r.exit_code == 2 and "strategy" in r.output

def test_chunk_without_documents(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 2 and "ragpipe ingest" in r.output and "Traceback" not in r.output


def test_yaml_syntax_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("chunking: {strategy: [unclosed\n")
    r = runner.invoke(app, ["run", "-c", str(p)])
    assert r.exit_code == 2 and "Traceback" not in r.output


def test_resume_unknown_run_id(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus)), "--resume", "nope"])
    assert r.exit_code == 2 and "no run" in r.output


def test_failed_source_exits_nonzero(tmp_path):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, tmp_path / "unmounted"))])
    assert r.exit_code == 1, r.output


# Indexing

FAKE_KEY = "pcsk-fake-pinecone-0003"
INDEX_BLOCKS = ("embedding: {provider: huggingface, model: test/fake}\n"
                "vector_store: {provider: pinecone}\n")


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """No real keys or .env, and no requirement for the index packages."""
    monkeypatch.chdir(tmp_path)
    for name in ("PINECONE_API_KEY", "GOOGLE_API_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [], "chroma": []})


@pytest.fixture
def pinecone_key(monkeypatch, isolated):
    monkeypatch.setenv("PINECONE_API_KEY", FAKE_KEY)


def index_file(tmp_path, n):
    path = tmp_path / "i.yaml"
    path.write_text(f"ingestion: {{paths: ['{documents(tmp_path, n)}']}}\n"
                    f"output_dir: '{tmp_path / 'data'}'\n{INDEX_BLOCKS}")
    return str(path)


def run_id_of(result):
    [run_id] = re.findall(r"^run_id: (\S+)$", result.output, re.M)  # printed exactly once
    return run_id


def test_missing_key_fails_before_ingest(tmp_path, isolated):
    for command in ("run", "index"):
        r = runner.invoke(app, [command, "-c", index_file(tmp_path, 3)])
        assert r.exit_code == 2 and "PINECONE_API_KEY is not set" in r.output, r.output
    assert not list(tmp_path.glob("data/*.jsonl"))


def test_index_without_vector_store(tmp_path, corpus, isolated):
    r = runner.invoke(app, ["index", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 2 and "vector_store" in r.output, r.output
    assert "Traceback" not in r.output


def test_run_indexes_and_index_only_indexes(tmp_path, pinecone_key, index_backend, monkeypatch):
    config = index_file(tmp_path, 3)
    r = runner.invoke(app, ["run", "-c", config])
    assert r.exit_code == 0 and "index_added: 3" in r.output, r.output
    assert r.output.startswith("run_id: ")
    for name in ("ingest_files", "run_chunking", "WebCrawlerLoader"):
        monkeypatch.setattr(f"ragpipe.graph.nodes.{name}", lambda *a: pytest.fail("not index only"))
    r = runner.invoke(app, ["index", "-c", config])
    assert r.exit_code == 0 and "index_added: 0" in r.output and "index_skipped: 3" in r.output, r.output
    assert "chunks:" not in r.output


def test_index_before_chunk(tmp_path, pinecone_key, index_backend):
    r = runner.invoke(app, ["index", "-c", index_file(tmp_path, 3)])
    assert r.exit_code == 2 and "ragpipe chunk" in r.output, r.output


def test_shrink_guard_exit_1(tmp_path, pinecone_key, index_backend, monkeypatch):
    runner.invoke(app, ["run", "-c", index_file(tmp_path, 10)])
    before = index_backend.texts()
    config = index_file(tmp_path, 3)

    # non-interactive: never waits, even with an answer on stdin
    r = runner.invoke(app, ["run", "-c", config], input="y\n")
    assert r.exit_code == 1 and "allow_shrink" in r.output and "[y/N]" not in r.output, r.output

    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    for answer in ("n\n", "\n"):  # declined, and the default
        r = runner.invoke(app, ["index", "-c", config], input=answer)
        assert r.exit_code == 1 and "from 10 to 3" in r.output and "not approved" in r.output, r.output
    assert index_backend.texts() == before

    r = runner.invoke(app, ["index", "-c", config], input="")  # end of input
    assert r.exit_code == 1 and "No answer" in r.output and "Traceback" not in r.output, r.output
    run_id = run_id_of(r)
    assert f"--resume {run_id}" in r.output and "--strategy" not in r.output

    monkeypatch.setattr(cli, "_is_terminal", lambda: False)
    r = runner.invoke(app, ["run", "-c", config, "--resume", run_id], input="y\n")
    assert r.exit_code == 1 and "approval" in r.output and "[y/N]" not in r.output, r.output
    assert index_backend.texts() == before

    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    r = runner.invoke(app, ["run", "-c", config, "--resume", run_id], input="y\n")
    assert r.exit_code == 0 and "index_deleted: 7" in r.output, r.output
    assert run_id_of(r) == run_id


def test_ctrl_c_at_the_prompt_deletes_nothing(tmp_path, pinecone_key, index_backend, monkeypatch):
    runner.invoke(app, ["run", "-c", index_file(tmp_path, 10)])
    before = index_backend.texts()
    config = index_file(tmp_path, 3)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)

    def interrupted(prompt):
        with pytest.raises(BusyError):  # the lock is held while the question is open
            with output_lock(tmp_path / "data"):
                pass
        raise KeyboardInterrupt

    monkeypatch.setattr("click.termui.visible_prompt_func", interrupted)
    r = runner.invoke(app, ["run", "-c", config])
    assert r.exit_code == 1 and "No answer" in r.output, r.output
    assert index_backend.texts() == before
    with output_lock(tmp_path / "data"):
        pass


def test_printed_resume_command_keeps_the_strategy(tmp_path, pinecone_key, index_backend, monkeypatch):
    """The --set options only fit the strategy given on the command line, not the config's."""
    args = ["--strategy", "recursive", "--set", "chunking.params.chunk_size=400",
            "--set", "chunking.params.chunk_overlap=0"]

    def config_of(n):
        path = Path(index_file(tmp_path, n))
        path.write_text(path.read_text() + "chunking: {strategy: small_to_big}\n")
        return str(path)

    r = runner.invoke(app, ["run", "-c", config_of(10), *args])
    assert r.exit_code == 0, r.output
    config = config_of(3)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    r = runner.invoke(app, ["run", "-c", config, *args], input="")  # end of input
    assert r.exit_code == 1 and "No answer" in r.output, r.output

    [later] = re.findall(r"To answer later: (.+)$", r.output, re.M)
    program, *command = shlex.split(later)
    assert program == "ragpipe"
    r = runner.invoke(app, command, input="y\n")
    assert r.exit_code == 0 and "index_deleted: 7" in r.output, r.output
    assert len(index_backend.texts()) == 3


def test_run_id_shown_before_crash(tmp_path, corpus, isolated, monkeypatch):
    real = strategies.CHUNKERS["recursive"]
    monkeypatch.setitem(strategies.CHUNKERS, "recursive",
                        lambda d, c: (_ for _ in ()).throw(RuntimeError("boom")))
    config = str(cfg_file(tmp_path, corpus))
    r = runner.invoke(app, ["run", "-c", config])
    assert isinstance(r.exception, RuntimeError)
    run_id = run_id_of(r)
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", real)
    r = runner.invoke(app, ["run", "-c", config, "--resume", run_id])  # the lock was released
    assert r.exit_code == 0 and "chunks:" in r.output, r.output
    assert run_id_of(r) == run_id


def test_cli_busy_exit_3(tmp_path, corpus, isolated):
    config = str(cfg_file(tmp_path, corpus))
    with output_lock(tmp_path / "data"):
        r = runner.invoke(app, ["run", "-c", config])
    assert r.exit_code == 3 and "busy" in r.output and "run_id" not in r.output, r.output
    assert not (tmp_path / "data" / "documents.jsonl").exists()
    assert runner.invoke(app, ["run", "-c", config]).exit_code == 0


@pytest.mark.parametrize("where", ["message", "cause", "indexing"])
def test_traceback_hides_key(tmp_path, corpus, where):
    """A real process, so that Typer's own traceback printer runs."""
    code = (
        "import os, sys\n"
        "from ragpipe.chunking import strategies\n"
        "from ragpipe.cli import app\n"
        "from ragpipe.indexing.prepare import IndexingError\n"
        "def fail(*a):\n"
        "    key = os.environ['PINECONE_API_KEY']\n"
        "    if sys.argv[1] == 'indexing':\n"
        "        raise IndexingError('rejected ' + key)\n"
        "    if sys.argv[1] == 'cause':\n"
        "        try:\n"
        "            raise KeyError(key)\n"
        "        except KeyError as exc:\n"
        "            raise RuntimeError('request failed') from exc\n"
        "    raise RuntimeError('header was ' + key)\n"
        "strategies.CHUNKERS['recursive'] = fail\n"
        "app(['run', '-c', sys.argv[2]])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, where, str(cfg_file(tmp_path, corpus))],
        capture_output=True, text=True, cwd=tmp_path,
        env={**os.environ, "PINECONE_API_KEY": FAKE_KEY})
    # "cause": the chain that held the key is dropped; otherwise the key is masked in place
    shown = "request failed" if where == "cause" else "[masked]"
    assert done.returncode != 0 and shown in done.stdout + done.stderr, done.stderr
    assert FAKE_KEY not in done.stdout + done.stderr
    for path in (tmp_path / "data").iterdir():
        assert FAKE_KEY.encode() not in path.read_bytes(), path
    assert app.pretty_exceptions_show_locals is False


# Search


class FoundStore:
    def __init__(self, *texts):
        self.texts = texts

    def similarity_search_with_score(self, query, k=4, **kwargs):
        return [(Document(page_content=text, metadata={
            "chunk_id": str(i), "source": f"docs/{i}\x07.txt", "title": "The\x1b[31m Title\u202e",
            "start_index": 0}), 0.9 - i / 10) for i, text in enumerate(self.texts)]


@pytest.fixture
def search_backend(monkeypatch, isolated):
    """Replaces opening the store; records the configs it was opened with."""
    backend = SimpleNamespace(store=FoundStore(), opened=[])

    def read(cfg, namespace):
        backend.opened.append((cfg, namespace))
        return backend.store

    monkeypatch.setitem(stores.STORE_READERS, "pinecone", read)
    monkeypatch.setenv("PINECONE_API_KEY", FAKE_KEY)
    return backend


def test_search_command(tmp_path, search_backend):
    search_backend.store = FoundStore("Alpha passage\nwith\x1b]0;x\x07 control\x00 " + "long " * 200,
                                      "Beta passage")
    r = runner.invoke(app, ["search", "what is alpha?", "-c", index_file(tmp_path, 1)], color=True)
    assert r.exit_code == 0, r.output
    for wanted in ("The[31m Title", "docs/0.txt", "docs/1.txt", "0.900", "0.800",
                   "Alpha passage with", "Beta passage", "..."):
        assert wanted in r.output, r.output
    assert r.output.index("docs/0.txt") < r.output.index("docs/1.txt")
    assert not {c for c in r.output if c != "\n" and not c.isprintable()}
    assert max(map(len, r.output.splitlines())) < 250
    assert not (tmp_path / "data").exists()  # nothing written, no lock


def test_search_options(tmp_path, search_backend):
    args = ["search", "q", "-c", index_file(tmp_path, 1), "--strategy", "small_to_big",
            "--set", "retrieval.k=3"]
    r = runner.invoke(app, args)
    assert r.exit_code == 0 and "No passages found" in r.output, r.output
    [(cfg, namespace)] = search_backend.opened
    assert namespace == "small_to_big" and cfg.retrieval.k == 3


@pytest.mark.parametrize("command", ["search", "eval"])
@pytest.mark.parametrize("in_config,options,mode,reranks", [
    ("{}", [], "dense", False),
    ("{mode: hybrid, rerank: {batch_size: 4}}", [], "hybrid", True),
    ("{mode: hybrid, rerank: {batch_size: 4}}", ["--search", "dense", "--no-rerank"],
     "dense", False),
    ("{}", ["--search", "hybrid", "--rerank"], "hybrid", True),
    ("{rerank: {batch_size: 4}}", ["--rerank"], "dense", True),
])
def test_cli_overrides_config(tmp_path, isolated, monkeypatch, command, in_config, options,
                              mode, reranks):
    seen = []

    class Stop(ValueError):
        pass

    def opened(cfg, *args):
        seen.append(cfg)
        raise Stop("far enough")

    config = tmp_path / "options.yaml"
    config.write_text(
        "embedding: {provider: huggingface, model: test/fake}\n"
        f"vector_store: {{provider: pinecone}}\nretrieval: {in_config}\n"
        "evaluation: {benchmarks: [x.json], corpus_root: .}\n")
    monkeypatch.setattr(stores, "check_index_ready", lambda cfg: None)
    monkeypatch.setattr("ragpipe.query.retrieve.open_store", opened)
    monkeypatch.setattr("ragpipe.evaluation.legalbench.load_items", opened)
    args = ["search", "q"] if command == "search" else ["eval", "retrieval"]
    r = runner.invoke(app, [*args, "-c", str(config), *options])
    assert r.exit_code == 2 and "far enough" in r.output, r.output
    [cfg] = seen
    assert cfg.retrieval.mode == mode
    assert (cfg.retrieval.rerank is not None) == reranks
    if reranks:
        assert cfg.retrieval.rerank.batch_size == (4 if "batch_size" in in_config else 32)


def test_search_option_values(tmp_path, search_backend):
    r = runner.invoke(app, ["search", "q", "-c", index_file(tmp_path, 1), "--search", "keyword"])
    assert r.exit_code == 2 and search_backend.opened == []


@pytest.mark.parametrize("options,label", [
    ([], "similarity"), (["--search", "hybrid"], "reciprocal rank fusion"),
    (["--search", "hybrid", "--rerank"], "reranker"),
])
def test_search_says_which_score_is_shown(tmp_path, search_backend, monkeypatch, options, label):
    pytest.importorskip("rank_bm25")
    from ragpipe.query import rerank

    model = plain_model(lambda pairs, **kwargs: [-2.5] * len(pairs))
    monkeypatch.setattr(rerank, "_load_model", lambda cfg, device: model)
    search_backend.store = FoundStore("Alpha passage")
    config = index_file(tmp_path, 1)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "chunks.jsonl").write_text("")
    r = runner.invoke(app, ["search", "alpha", "-c", config, *options])
    assert r.exit_code == 0, r.output
    assert label in r.output.splitlines()[0], r.output
    assert ("-2.500" in r.output) == ("--rerank" in options)


@pytest.mark.parametrize("file_text,message", [
    (None, "run `ragpipe chunk` first"),
    ('{"page_content": "a", "metadata": {"chunk_id": "a", "source": "a", "start_index": 0, '
     '"strategy": "small_to_big"}}\n', "small_to_big"),
])
def test_search_hybrid_refusal_exit_2(tmp_path, search_backend, file_text, message):
    pytest.importorskip("rank_bm25")
    config = index_file(tmp_path, 1)
    if file_text:
        (tmp_path / "data").mkdir()
        (tmp_path / "data" / "chunks.jsonl").write_text(file_text)
    r = runner.invoke(app, ["search", "q", "-c", config, "--search", "hybrid"])
    assert r.exit_code == 2 and message in r.output and "Traceback" not in r.output, r.output


def test_search_while_output_dir_is_busy(tmp_path, search_backend):
    config = index_file(tmp_path, 1)
    with output_lock(tmp_path / "data"):
        assert runner.invoke(app, ["search", "q", "-c", config]).exit_code == 0


def test_search_blank_question_opens_nothing(tmp_path, search_backend):
    r = runner.invoke(app, ["search", "  ", "-c", index_file(tmp_path, 1)])
    assert r.exit_code == 2 and "question" in r.output, r.output
    assert search_backend.opened == []


@pytest.mark.parametrize("problem,message", [
    ("key", "PINECONE_API_KEY is not set"),
    ("package", "pip install -e"),
    ("config", "Invalid config"),
    ("blocks", "vector_store"),
    ("index", "ragpipe index"),
])
def test_search_errors_exit_2(tmp_path, corpus, isolated, monkeypatch, problem, message):
    config = index_file(tmp_path, 1)
    extra = []
    if problem != "key":
        monkeypatch.setenv("PINECONE_API_KEY", FAKE_KEY)
    if problem == "package":
        monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [("no_such_package", "index")]})
    elif problem == "config":
        extra = ["--set", "retrieval.k=0"]
    elif problem == "blocks":
        config = str(cfg_file(tmp_path, corpus))
    elif problem == "index":
        extra = ["--set", "vector_store.provider=chroma"]
    r = runner.invoke(app, ["search", "q", "-c", config, *extra])
    assert r.exit_code == 2 and message in r.output and "Traceback" not in r.output, r.output
    assert FAKE_KEY not in r.output
    assert not (tmp_path / "data" / "chroma").exists()


@pytest.mark.parametrize("error,padding", [("RuntimeError", ""), ("RuntimeError", " \n"),
                                           ("ValueError", " \n")])
def test_search_traceback_hides_key(tmp_path, error, padding):
    """A real process, so that Typer's own traceback printer runs."""
    code = (
        "import os, sys\n"
        "from ragpipe.indexing import stores\n"
        "from ragpipe.cli import app\n"
        "def fail(cfg, namespace):\n"
        f"    raise {error}('header was ' + os.environ['PINECONE_API_KEY'].strip())\n"
        "stores._PACKAGES['pinecone'] = []\n"
        "stores.STORE_READERS['pinecone'] = fail\n"
        "app(['search', 'q', '-c', sys.argv[1]])\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, index_file(tmp_path, 1)], capture_output=True, text=True,
        cwd=tmp_path, env={**os.environ, "PINECONE_API_KEY": FAKE_KEY + padding})
    assert done.returncode != 0 and "[masked]" in done.stdout + done.stderr, done.stderr
    assert FAKE_KEY not in done.stdout + done.stderr


# Run status


def test_run_writes_status(tmp_path, corpus, isolated, monkeypatch):
    seen = []
    real = strategies.CHUNKERS["recursive"]

    def watched(*args):
        seen.append(read_status(tmp_path / "data"))
        return real(*args)

    monkeypatch.setitem(strategies.CHUNKERS, "recursive", watched)
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 0, r.output
    during, after = seen[0], read_status(tmp_path / "data")
    assert during.state == "running" and during.finished_at is None and during.exit_code is None
    assert during.pid == os.getpid() and during.run_id == run_id_of(r)
    assert after.state == "ok" and after.exit_code == 0 and after.finished_at >= after.started_at
    assert after.run_id == during.run_id and after.started_at == during.started_at
    assert after.counts["documents"] > 0 and after.counts["chunks"] > 0
    assert any("broken.pdf" in e["message"] and e["stage"] == "ingest" for e in after.errors)


def test_validation_failure_writes_failed_status(tmp_path, corpus, isolated, monkeypatch):
    monkeypatch.setattr("ragpipe.graph.nodes.validate_chunks", lambda *a: ["chunk too long"])
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    found = read_status(tmp_path / "data")
    assert r.exit_code == found.exit_code == 1 and found.state == "failed", r.output
    assert {"stage": "validate", "message": "chunk too long"} in found.errors


def test_crash_writes_failed_status(tmp_path, corpus, pinecone_key, monkeypatch):
    def fail(*args):
        raise RuntimeError("boom " + FAKE_KEY)

    monkeypatch.setitem(strategies.CHUNKERS, "recursive", fail)
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    found = read_status(tmp_path / "data")
    assert r.exit_code == found.exit_code == 1 and found.state == "failed", r.output
    assert found.counts["documents"] > 0  # what the run had done before it crashed
    assert any("broken.pdf" in e["message"] for e in found.errors)
    assert "boom [masked]" in found.errors[-1]["message"]
    assert FAKE_KEY not in (tmp_path / "data" / "run_status.json").read_text()


def test_exit_code_2_is_recorded(tmp_path, isolated, monkeypatch):
    """A failure found after the lock is taken: `index` before any chunks."""
    write_status(tmp_path / "data", RunStatus("old", 1, "t", "t", 0, {}, []))
    monkeypatch.setattr(stores, "check_index_ready", lambda cfg: None)
    r = runner.invoke(app, ["index", "-c", index_file(tmp_path, 3)])
    found = read_status(tmp_path / "data")
    assert r.exit_code == found.exit_code == 2 and found.run_id != "old", r.output
    assert "ragpipe chunk" in found.errors[-1]["message"]


def test_busy_does_not_overwrite_status(tmp_path, corpus, isolated):
    running = RunStatus("other", os.getpid(), "2026-12-25T10:00:00+00:00", None, None, {}, [])
    write_status(tmp_path / "data", running)
    before = (tmp_path / "data" / "run_status.json").read_bytes()
    with output_lock(tmp_path / "data"):
        r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 3, r.output
    assert (tmp_path / "data" / "run_status.json").read_bytes() == before


def test_status_follows_the_output_dir_really_used(tmp_path, corpus, isolated, monkeypatch):
    config = str(cfg_file(tmp_path, corpus))
    other = tmp_path / "other"
    r = runner.invoke(app, ["run", "-c", config, "--set", f"output_dir={other}"])
    assert r.exit_code == 0 and read_status(other).run_id == run_id_of(r), r.output
    assert read_status(tmp_path / "data") is None

    # a resumed run writes to its stored output_dir, which is not the one of its checkpoint
    stored = tmp_path / "stored"
    cfg = load_config(Path(config), [f"output_dir={stored}"])
    values = {"config": cfg.model_dump(mode="json"), "stages": ["ingest"]}
    monkeypatch.setattr(cli, "stored_run", lambda *a: values)
    monkeypatch.setattr(cli, "run_pipeline", lambda *a, **k: {"counts": {"documents": 7}})
    r = runner.invoke(app, ["run", "-c", config, "--resume", "earlier"])
    assert r.exit_code == 0, r.output
    assert read_status(stored).run_id == "earlier" and read_status(stored).counts == {"documents": 7}
    assert read_status(tmp_path / "data") is None


@pytest.mark.parametrize("command", ["ingest", "crawl", "chunk", "search", "eval"])
def test_other_commands_leave_status_alone(tmp_path, corpus, isolated, command):
    config = str(cfg_file(tmp_path, corpus))
    args = {"search": ["search", "q"], "eval": ["eval", "retrieval"]}.get(command, [command])
    runner.invoke(app, ["ingest", "-c", config])
    runner.invoke(app, [*args, "-c", config])
    assert not (tmp_path / "data" / "run_status.json").exists()


def test_status_that_cannot_be_written_does_not_fail_the_run(tmp_path, corpus, isolated):
    (tmp_path / "data" / "run_status.json").mkdir(parents=True)
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 0 and "chunks:" in r.output, r.output


# A real process whose chunking hangs or fails, so that signals and exit codes are the real ones.
STOPPABLE = """
import sys, time
from pathlib import Path
from ragpipe.chunking import strategies
from ragpipe.cli import app

def hang(*args):
    Path("hanging").write_text("")
    time.sleep(60)

strategies.CHUNKERS["recursive"] = hang
app(["run", "-c", sys.argv[1]])
"""


@pytest.mark.parametrize("sent,code", [(signal.SIGINT, 130), (signal.SIGTERM, 143),
                                       (signal.SIGKILL, -9)])
def test_stopped_run_status(tmp_path, corpus, isolated, sent, code):
    config = str(cfg_file(tmp_path, corpus))
    process = subprocess.Popen([sys.executable, "-c", STOPPABLE, config], cwd=tmp_path,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 30
        while not (tmp_path / "hanging").exists():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        assert read_status(tmp_path / "data").state == "running"
        process.send_signal(sent)
        assert process.wait(timeout=30) == code
    finally:
        process.kill()
        process.wait()
    found = read_status(tmp_path / "data")
    if sent == signal.SIGKILL:
        assert found.finished_at is None and found.state == "interrupted"
    else:
        assert found.state == "failed" and found.exit_code == code
        assert found.counts["documents"] > 0
        assert any("broken.pdf" in e["message"] for e in found.errors)
        assert "stopped" in found.errors[-1]["message"]
    with output_lock(tmp_path / "data"):
        pass


@pytest.mark.parametrize("code", [1, 2, 3])
def test_module_exit_codes(tmp_path, corpus, isolated, code):
    source = tmp_path / "unmounted" if code == 1 else corpus
    config = str(cfg_file(tmp_path, source))
    command = "chunk" if code == 2 else "run"
    held = output_lock(tmp_path / "data") if code == 3 else contextlib.nullcontext()
    with held:
        done = subprocess.run([sys.executable, "-m", "ragpipe.cli", command, "-c", config],
                              cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == code, done.stdout + done.stderr
    if code == 1:
        assert read_status(tmp_path / "data").exit_code == 1


# Approving a shrink from the command line


def test_approve_count(tmp_path, pinecone_key, index_backend, monkeypatch):
    runner.invoke(app, ["run", "-c", index_file(tmp_path, 10)])
    config = index_file(tmp_path, 3)
    runner.invoke(app, ["ingest", "-c", config])
    runner.invoke(app, ["chunk", "-c", config])
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)  # still no prompt
    r = runner.invoke(app, ["index", "-c", config, "--approve-count", "3"], input="n\n")
    assert r.exit_code == 0 and "index_deleted: 7" in r.output and "[y/N]" not in r.output, r.output
    assert len(index_backend.texts()) == 3
    assert read_status(tmp_path / "data").state == "ok"


def test_stale_approval_refused(tmp_path, pinecone_key, index_backend):
    runner.invoke(app, ["run", "-c", index_file(tmp_path, 100)])
    before = index_backend.texts()
    config = index_file(tmp_path, 39)
    runner.invoke(app, ["ingest", "-c", config])
    runner.invoke(app, ["chunk", "-c", config])
    r = runner.invoke(app, ["index", "-c", config, "--approve-count", "40"])
    assert r.exit_code == 1 and "shrink" in r.output, r.output
    assert index_backend.texts() == before
    found = read_status(tmp_path / "data")
    assert found.state == "failed" and found.errors[-1]["stage"] == "index_failed"


@pytest.mark.parametrize("args", [
    ["index", "--approve-count", "0"], ["index", "--approve-count", "-3"],
    ["index", "--approve-count", "x"], ["run", "--approve-count", "3"],
])
def test_approve_count_refused(tmp_path, isolated, args):
    r = runner.invoke(app, [*args, "-c", index_file(tmp_path, 3)])
    assert r.exit_code == 2 and not (tmp_path / "data").exists(), r.output


# Ask

GOOGLE_KEY = "AIza-fake-google-key-0012"
ANSWER_LLM = "llm: {model: fake-gemini}\n"


@pytest.fixture
def ask_backend(monkeypatch, search_backend):
    """The search backend, a key, and a fake chat model in place of Gemini."""
    pytest.importorskip("langchain_google_genai")
    from test_generate import fake, reply

    from ragpipe.query import graph as query_graph

    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    for name in ("GEMINI_API_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_PUBLIC_KEY"):
        monkeypatch.delenv(name, raising=False)
    search_backend.store = FoundStore("Alpha passage", "Beta passage")
    search_backend.llm = fake(reply("Beta says so [2].", [2]))
    search_backend.reply = reply
    monkeypatch.setattr(query_graph, "build_llm", lambda settings: search_backend.llm)
    return search_backend


def ask_file(tmp_path, extra=ANSWER_LLM):
    path = tmp_path / "ask.yaml"
    path.write_text(f"output_dir: '{tmp_path / 'data'}'\n{INDEX_BLOCKS}{extra}")
    return str(path)


def test_ask_command(tmp_path, ask_backend):
    ask_backend.llm.replies = [ask_backend.reply(
        "Line one\x1b]0;x\x07 [2].\r\n\nLine\u202e two [1][9].", [2])]
    r = runner.invoke(app, ["ask", "what is beta?", "-c", ask_file(tmp_path)], color=True)
    assert r.exit_code == 0, r.output
    lines = r.output.splitlines()
    assert lines[:3] == ["Line one]0;x [2].", "", "Line two [1]."], r.output
    # in the order first cited, under the numbers the answer uses
    assert r.output.index("[2] The[31m Title") < r.output.index("[1] The[31m Title")
    assert r.output.index("docs/1.txt") < r.output.index("docs/0.txt")
    assert not {c for c in r.output if c != "\n" and not c.isprintable()}
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["usage.jsonl"]


def test_ask_uncited_answer_says_so(tmp_path, ask_backend):
    ask_backend.llm.replies = [ask_backend.reply("It just is.", [])]
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 0 and "cites none of the sources" in r.output, r.output
    assert "docs/0.txt" not in r.output


def test_ask_refusal(tmp_path, ask_backend):
    ask_backend.llm.replies = [ask_backend.reply("Not in the sources.", [1])]
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 0 and r.output.strip() == "not in the sources", r.output


def test_ask_nothing_found(tmp_path, ask_backend):
    ask_backend.store = FoundStore()
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 0, r.output
    assert "not in the sources" in r.output and "No passages found" in r.output
    assert ask_backend.llm.prompts == []


def test_ask_options(tmp_path, ask_backend):
    args = ["ask", "q", "-c", ask_file(tmp_path), "--strategy", "small_to_big",
            "--set", "retrieval.k=3", "--search", "dense", "--no-rerank"]
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    [(cfg, namespace)] = ask_backend.opened
    assert namespace == "small_to_big" and cfg.retrieval.k == 3


@pytest.mark.parametrize("response,message", [
    (dict(finish="MAX_TOKENS"), "cut off"),
    (dict(finish="SAFETY", content=""), "SAFETY"),
    (dict(content="not json"), "malformed"),
    (dict(content=""), "empty"),
])
def test_ask_bad_response_exit_1(tmp_path, ask_backend, response, message):
    ask_backend.llm.replies = [ask_backend.reply("HALF [1]", **response)]
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 1 and message in r.output, r.output
    assert "Traceback" not in r.output and "HALF" not in r.output


def test_ask_cap_exit_1(tmp_path, ask_backend):
    config = ask_file(tmp_path, "llm: {model: fake-gemini, daily_request_cap: 1}\n")
    assert runner.invoke(app, ["ask", "q", "-c", config]).exit_code == 0
    r = runner.invoke(app, ["ask", "q", "-c", config])
    assert r.exit_code == 1 and "daily request cap" in r.output, r.output
    assert len(ask_backend.llm.prompts) == 1


def test_ask_api_error_hides_key(tmp_path, ask_backend):
    ask_backend.llm.replies = [RuntimeError(f"rejected {GOOGLE_KEY}")]
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 1 and "[masked]" in r.output, r.output
    assert GOOGLE_KEY not in r.output and "Traceback" not in r.output


def test_missing_google_key(tmp_path, ask_backend, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    r = runner.invoke(app, ["ask", "q", "-c", ask_file(tmp_path)])
    assert r.exit_code == 2 and "GOOGLE_API_KEY" in r.output, r.output
    assert ask_backend.opened == [] and ask_backend.llm.prompts == []
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("problem,message", [
    ("blank", "question"), ("llm", "llm block"), ("model", "model"),
    ("package", "pip install -e"), ("blocks", "vector_store")])
def test_ask_errors_exit_2(tmp_path, corpus, ask_backend, monkeypatch, problem, message):
    from ragpipe.query import generate

    config, question = ask_file(tmp_path), "q"
    if problem == "blank":
        question = "  "
    elif problem == "llm":
        config = ask_file(tmp_path, "")
    elif problem == "model":
        config = ask_file(tmp_path, "llm: {temperature: 0}\n")
    elif problem == "package":
        monkeypatch.setattr(generate, "_installed", lambda name: False)
    else:
        config = str(cfg_file(tmp_path, corpus))
        Path(config).write_text(Path(config).read_text() + ANSWER_LLM)
    r = runner.invoke(app, ["ask", question, "-c", config])
    assert r.exit_code == 2 and message in r.output and "Traceback" not in r.output, r.output
    assert ask_backend.opened == [] and ask_backend.llm.prompts == []


def test_agent_cannot_reach_ask(tmp_path, corpus, monkeypatch):
    from test_retrieve import INDEX_BLOCKS_FOR_AGENT, forbid_models

    from ragpipe.agent.graph import graph as agent_graph
    from ragpipe.query import generate, graph as query_graph

    loaded = forbid_models(monkeypatch)
    for module, name in ((query_graph, "ask"), (generate, "build_llm"),
                         (generate, "answer_question"), (stores, "open_store")):
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("an agent reached ask"))
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    payload = yaml.safe_load(INDEX_BLOCKS_FOR_AGENT + ANSWER_LLM)
    payload |= {"ingestion": {"paths": [str(corpus)]}, "output_dir": str(tmp_path / "data" / "run")}

    def send(body):
        out = agent_graph.invoke({"messages": [{"role": "user", "content": json.dumps(body)}]})
        return json.loads(out["messages"][-1].content)

    assert send(payload)["status"] == "ok"
    for stage in ("ask", "generate"):
        assert send({**payload, "stages": [stage]})["status"] == "error"
    assert loaded == [] and not (tmp_path / "data" / "run" / "usage.jsonl").exists()
