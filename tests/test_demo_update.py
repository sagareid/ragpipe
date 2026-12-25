"""The Update tab, with ``start_update`` stubbed: no run is started."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("streamlit")

from test_demo import (BLOCKS, LLM, PINECONE_KEY, ask, backend, config_file, here,  # noqa: E402,F401
                       page, rich, shown)

from ragpipe.demo import update  # noqa: E402
from ragpipe.indexing.pipeline import Shrink  # noqa: E402
from ragpipe.lock import output_lock  # noqa: E402
from ragpipe.runs import RunStatus, _process_start, write_status  # noqa: E402


def now(days=0):
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def status(out, run_id="old", exit_code=0, finished=True, pid=None, days=0, counts=None,
           errors=None):
    pid = pid or os.getpid()
    done = now(days) if finished else None
    write_status(Path(out), RunStatus(run_id, pid, now(days), done,
                                      exit_code if finished else None, counts or {},
                                      errors or [], _process_start(pid)))


class Process:
    def __init__(self, pid=999999999, code=None):
        self.pid, self.returncode = pid, code

    def poll(self):
        return self.returncode


@pytest.fixture
def updates(here, monkeypatch):
    """A config with a key, and ``start_update`` replaced."""
    monkeypatch.setenv("PINECONE_API_KEY", PINECONE_KEY)
    update.LAUNCHES.clear()
    update.SHRINKS.clear()
    made = SimpleNamespace(calls=[], process=Process(), log=here / "run.log",
                           config=config_file(here), out=here / "data", shrink=None)
    made.log.write_text("run_id: abc\nstarting\n", encoding="utf-8")

    def start(config, approve_count=None):
        made.calls.append((Path(config), approve_count))
        return made.process, made.log

    monkeypatch.setattr(update, "start_update", start)
    monkeypatch.setattr(update, "check_shrink", lambda cfg, out: made.shrink)
    yield made
    update.LAUNCHES.clear()
    update.SHRINKS.clear()


def click(at, key="update_0"):
    at.button(key=key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_button_starts_one_update(updates, monkeypatch):
    first, second = page(monkeypatch, updates.config), page(monkeypatch, updates.config)
    click(first)
    click(second)  # another browser tab, drawn before the update started
    assert updates.calls == [(updates.config, None)]
    # a double click: the button is disabled by the first, so the second cannot be made
    assert first.button(key="update_0").disabled and second.button(key="update_0").disabled
    assert "starting" in shown(first)


def test_button_disabled_while_running(updates, monkeypatch):
    status(updates.out, finished=False)  # this process: alive
    at = page(monkeypatch, updates.config)
    assert at.button(key="update_0").disabled and "running" in shown(at)


def test_two_configs_of_one_folder_do_not_run_together(updates, here, monkeypatch):
    other = config_file(here, name="w.yaml")
    at = page(monkeypatch, updates.config,
              update_configs=[str(updates.config), str(other)])
    click(at)
    assert at.button(key="update_1").disabled and len(updates.calls) == 1


def test_page_finds_running_update(updates, monkeypatch):
    status(updates.out, run_id="from-before", finished=False)
    at = page(monkeypatch, updates.config)  # a new session, after a restart of the server
    assert "from-before" in shown(at) and "running" in shown(at)
    assert at.button(key="update_0").disabled and updates.calls == []


def test_interrupted_run_allows_a_new_one(updates, monkeypatch):
    status(updates.out, finished=False, pid=999999999)
    at = page(monkeypatch, updates.config)
    assert "interrupted" in shown(at) and not at.button(key="update_0").disabled


@pytest.mark.parametrize("code", [2, 3])
def test_busy_message(updates, monkeypatch, code):
    status(updates.out, run_id="earlier")
    at = click(page(monkeypatch, updates.config))
    updates.process.returncode = code  # ended without writing a status
    updates.log.write_text("x\n" * 5000 + f"Error: **busy** with another run {PINECONE_KEY}\n",
                           encoding="utf-8")
    at.run()
    text = shown(at)
    assert f"exit code {code}" in text and "busy** with another run" in text
    assert PINECONE_KEY not in text and "busy" not in rich(at) and "Traceback" not in text
    assert len(text) < 20000 and not at.button(key="update_0").disabled


def test_status_of_the_new_run_is_recognised(updates, monkeypatch):
    status(updates.out, run_id="earlier", pid=updates.process.pid)  # a reused pid
    at = click(page(monkeypatch, updates.config))
    assert "starting" in shown(at)
    status(updates.out, run_id="mine", exit_code=2, pid=updates.process.pid,
           errors=[{"stage": "run", "message": "nothing to index"}])
    updates.process.returncode = 2
    at.run()
    text = shown(at)
    assert "mine" in text and "nothing to index" in text and "starting" in text  # the log's end


def test_result_shows_counts(updates, monkeypatch):
    status(updates.out, run_id="done", counts={
        "documents": 12, "index_added": 3, "index_skipped": 40, "index_deleted": 2},
        errors=[{"stage": "crawl", "message": "https://x.test/a: HTTP 500 <b>x</b>"}])
    at = page(monkeypatch, updates.config)
    text = shown(at)
    for wanted in ("added: 3", "skipped: 40", "deleted: 2", "documents: 12", "HTTP 500",
                   datetime.now(timezone.utc).strftime("%Y-%m-%d")):
        assert wanted in text, wanted
    assert "<b>" not in rich(at)


def shrunk(updates, new):
    updates.shrink = Shrink(100, new, "recursive")
    status(updates.out, run_id="refused", exit_code=1,
           errors=[{"stage": "index_failed", "message": "namespace would shrink"}])
    (updates.out / "chunks.jsonl").write_text("", encoding="utf-8")


def test_shrink_needs_approval(updates, monkeypatch):
    shrunk(updates, 39)
    at = page(monkeypatch, updates.config)
    assert "100" in shown(at) and "39" in shown(at) and updates.calls == []
    assert "39" in at.button(key="approve_0").label
    click(at, "approve_0")
    assert updates.calls == [(updates.config, 39)]


def test_no_approval_for_zero_chunks(updates, monkeypatch):
    shrunk(updates, 0)
    at = page(monkeypatch, updates.config)
    assert "100" in shown(at) and not [b for b in at.button if b.key == "approve_0"]
    assert "never" in shown(at)


def test_stale_approval_is_not_sent_for_another_count(updates, monkeypatch):
    shrunk(updates, 39)
    at = page(monkeypatch, updates.config)
    updates.shrink = Shrink(100, 38, "recursive")
    (updates.out / "chunks.jsonl").write_text("changed", encoding="utf-8")
    at.button(key="approve_0").click().run()
    assert updates.calls in ([], [(updates.config, 39)])  # never a count that was not shown


def test_update_disabled_without_pinecone_key(updates, monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY")
    at = page(monkeypatch, updates.config)
    assert at.button(key="update_0").disabled and "PINECONE_API_KEY is not set" in shown(at)


@pytest.mark.parametrize("days,warned", [(5, True), (4, False)])
def test_stale_index_warning(updates, monkeypatch, days, warned):
    status(updates.out, days=days)
    at = page(monkeypatch, updates.config)
    assert any("7 days" in w.value for w in at.warning) == warned


def test_last_failed_update_is_said(updates, monkeypatch):
    status(updates.out, exit_code=1, errors=[{"stage": "run", "message": "boom"}])
    assert "did not succeed" in shown(page(monkeypatch, updates.config))


def test_each_config_has_its_button_and_folder(updates, here, monkeypatch):
    other = config_file(here, name="w.yaml", output="w")
    status(here / "w", run_id="wiki-run")
    at = page(monkeypatch, updates.config, update_configs=[str(updates.config), str(other)])
    assert "wiki-run" in shown(at)
    click(at, "update_1")
    assert updates.calls == [(other, None)]


def test_search_reloads_after_update(updates, backend, monkeypatch):
    status(updates.out, run_id="first")
    at = ask(page(monkeypatch, updates.config), "q one?")
    ask(at, "q two?")
    assert (backend.opened, backend.models) == (1, 1)
    status(updates.out, run_id="second")
    backend.store.texts = ["New alpha.", "New beta."]
    ask(at, "q three?")
    assert (backend.opened, backend.models) == (2, 1)  # the store again, the model not
    assert "New beta." in shown(at)


# An update in another process, with a real Chroma index
UPDATE_IN_ANOTHER_PROCESS = """
import sys
from langchain_core.embeddings import DeterministicFakeEmbedding
from ragpipe.cli import app
from ragpipe.embedding import embedders

embedders.EMBEDDERS["huggingface"] = lambda cfg: DeterministicFakeEmbedding(size=8)
app(["run", "-c", sys.argv[1]])
"""


def test_reopened_chroma_sees_what_another_process_indexed(here, monkeypatch):
    pytest.importorskip("langchain_chroma")
    monkeypatch.undo()  # the real package check
    monkeypatch.chdir(here)
    from langchain_core.embeddings import DeterministicFakeEmbedding

    from ragpipe.config import load_config
    from ragpipe.demo import data

    (here / "corpus").mkdir()
    config = config_file(here, "ingestion: {paths: [./corpus]}\n"
                               "embedding: {provider: huggingface, model: test/fake}\n"
                               "vector_store: {provider: chroma}\n")

    def index_elsewhere():
        done = subprocess.run([sys.executable, "-c", UPDATE_IN_ANOTHER_PROCESS, str(config)],
                              cwd=here, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stdout + done.stderr

    def open_and_search():
        store = data.open_shared_store(load_config(config),
                                       lambda settings, build: DeterministicFakeEmbedding(size=8))
        return sorted(d.page_content for d in store.similarity_search("anything", k=10))

    (here / "corpus" / "a.txt").write_text("First file.", encoding="utf-8")
    index_elsewhere()
    assert open_and_search() == ["First file."]
    (here / "corpus" / "b.txt").write_text("Second file.", encoding="utf-8")
    index_elsewhere()
    assert open_and_search() == ["First file.", "Second file."]
