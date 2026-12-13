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
