# tests/test_agent_graph.py
import json
from langchain_core.messages import HumanMessage
from ragpipe.agent.graph import graph

def call(text):
    out = graph.invoke({"messages": [HumanMessage(content=text)]})
    return json.loads(out["messages"][-1].content)

def payload(corpus, out, extra=""):
    return f"ingestion: {{paths: ['{corpus}']}}\nchunking: {{strategy: small_to_big}}\noutput_dir: '{out}'\nstages: [ingest, chunk]\n{extra}"

def roots(monkeypatch, tmp_path, corpus):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(corpus.parent))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))

def test_agent_runs_pipeline(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus, tmp_path / "data" / "a"))
    assert r["status"] == "ok" and r["counts"]["parents"] > 0 and r["run_id"]
    assert r["paths"]["parents"].endswith("parents.jsonl")
    assert any("broken.pdf" in e["message"] for e in r["errors"])  # warning, still ok

def test_agent_error_reply_not_exception(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    for bad in ["chunking: {strategy: nope}", "", "ingestion: {paths: ['/etc']}"]:
        r = call(bad)
        assert r["status"] == "error" and r["message"]

def test_agent_failed_status(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus / "missing", tmp_path / "data" / "b"))
    assert r["status"] == "failed" and any(e["stage"] == "ingest_failed" for e in r["errors"])

def test_agent_resume_unknown(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus, tmp_path / "data" / "c", "resume: nope"))
    assert r["status"] == "error" and "no run" in r["message"]

def test_agent_content_blocks(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    text = payload(corpus, tmp_path / "data" / "d")
    out = graph.invoke({"messages": [HumanMessage(content=[{"type": "text", "text": text}])]})
    assert json.loads(out["messages"][-1].content)["status"] == "ok"


def test_agent_rejects_default_output_dir(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    monkeypatch.chdir(tmp_path)
    r = call(f"ingestion: {{paths: ['{corpus}']}}\nstages: [ingest]")
    assert r["status"] == "error" and "subfolder" in r["message"]


def test_agent_busy_when_output_dir_locked(tmp_path, corpus, monkeypatch):
    from ragpipe.agent.graph import output_lock
    roots(monkeypatch, tmp_path, corpus)
    out = tmp_path / "data" / "shared"
    with output_lock(out):
        r = call(payload(corpus, out))
    assert r["status"] == "error" and "busy" in r["message"]
    assert call(payload(corpus, out))["status"] == "ok"  # lock released


def test_agent_resume_rechecks_stored_config(tmp_path, corpus, monkeypatch):
    from ragpipe.config import Config
    from ragpipe.graph.builder import run_pipeline
    from ragpipe.chunking import strategies
    import pytest as _pytest
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path / "elsewhere"))  # excludes the CLI run's corpus
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    out = tmp_path / "data" / "cli-run"
    cfg = Config.model_validate({"ingestion": {"paths": [str(corpus)]}, "output_dir": str(out)})
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", lambda d, c: (_ for _ in ()).throw(RuntimeError("boom")))
    with _pytest.raises(RuntimeError):
        run_pipeline(cfg, ["ingest", "chunk"], run_id="cli1")
    r = call(f"output_dir: '{out}'\nresume: cli1")
    assert r["status"] == "error" and "outside the allowed roots" in r["message"]
