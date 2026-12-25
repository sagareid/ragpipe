# tests/test_cli.py
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from test_graph import documents, index_backend  # noqa: F401  (index_backend is a fixture)
from typer.testing import CliRunner

from ragpipe import cli
from ragpipe.chunking import strategies
from ragpipe.cli import app
from ragpipe.indexing import stores
from ragpipe.io import read_jsonl
from ragpipe.lock import BusyError, output_lock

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
