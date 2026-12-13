# tests/test_graph.py
import pytest
from langchain_core.documents import Document
from ragpipe.config import Config
from ragpipe.graph.builder import build_ingestion_graph, run_pipeline
from ragpipe.graph import nodes
from ragpipe.chunking import strategies
from ragpipe.crawling.web_loader import CrawlResult
from ragpipe.io import read_jsonl

def make_cfg(tmp_path, corpus=None, seeds=(), strategy="recursive"):
    return Config.model_validate({
        "ingestion": {"paths": [str(corpus)] if corpus else []},
        "crawling": {"seeds": list(seeds)},
        "chunking": {"strategy": strategy},
        "output_dir": str(tmp_path / "data")})

@pytest.fixture
def fake_crawler(monkeypatch):
    class Fake:
        def __init__(self, cfg): pass
        async def acrawl(self):
            return CrawlResult([Document(page_content="Web page text about chunking. " * 5,
                                         metadata={"source": "https://e.com/", "source_type": "web",
                                                   "doc_id": "w1", "content_hash": "h", "title": "Home"})],
                               ["https://e.com/x: 404"])
    monkeypatch.setattr(nodes, "WebCrawlerLoader", Fake)

def test_topology():
    m = build_ingestion_graph().get_graph().draw_mermaid()
    for n in ["plan", "ingest_files", "crawl_web", "merge_dedupe", "chunk_recursive", "chunk_small_to_big", "validate"]:
        assert n in m

def test_files_only_recursive(tmp_path, corpus):
    out = run_pipeline(make_cfg(tmp_path, corpus), ["ingest", "crawl", "chunk"])
    assert out["counts"]["documents"] > 0 and out["counts"]["chunks"] > 0
    assert out.get("web_docs_path") is None and out.get("parents_path") is None
    assert any(e["stage"] == "plan" for e in out["errors"])  # crawl requested, nothing configured

def test_both_sources_merge_and_errors(tmp_path, corpus, fake_crawler):
    out = run_pipeline(make_cfg(tmp_path, corpus, seeds=["https://e.com/"]), ["ingest", "crawl", "chunk"])
    types = {d.metadata["source_type"] for d in read_jsonl(tmp_path / "data" / "documents.jsonl")}
    assert {"web", "md"} <= types
    stages = {e["stage"] for e in out["errors"]}
    assert {"ingest", "crawl"} <= stages  # broken.pdf + crawler 404, from parallel branches

def test_routes_to_small_to_big(tmp_path, corpus):
    out = run_pipeline(make_cfg(tmp_path, corpus, strategy="small_to_big"), ["ingest", "chunk"])
    assert out["counts"]["parents"] > 0 and (tmp_path / "data" / "parents.jsonl").exists()
    assert not [e for e in out["errors"] if e["stage"] == "validate"]

def test_chunk_only_reuses_documents(tmp_path, corpus, monkeypatch):
    run_pipeline(make_cfg(tmp_path, corpus), ["ingest"])
    monkeypatch.setattr(nodes, "ingest_files", lambda cfg: pytest.fail("re-ingested"))
    out = run_pipeline(make_cfg(tmp_path, corpus, strategy="small_to_big"), ["chunk"])
    assert out["counts"]["parents"] > 0

def test_resume_after_failure(tmp_path, corpus, monkeypatch):
    calls = {"ingest": 0}
    real_ingest = nodes.ingest_files
    def counting(cfg):
        calls["ingest"] += 1; return real_ingest(cfg)
    monkeypatch.setattr(nodes, "ingest_files", counting)
    real = strategies.CHUNKERS["recursive"]
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", lambda d, c: (_ for _ in ()).throw(RuntimeError("boom")))
    cfg = make_cfg(tmp_path, corpus)
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(cfg, ["ingest", "chunk"], run_id="r1")
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", real)
    out = run_pipeline(cfg, ["ingest", "chunk"], run_id="r1", resume=True)
    assert out["counts"]["chunks"] > 0 and calls["ingest"] == 1


def test_failed_ingest_keeps_previous_files(tmp_path, corpus):
    run_pipeline(make_cfg(tmp_path, corpus), ["ingest"])
    out = run_pipeline(make_cfg(tmp_path, tmp_path / "unmounted"), ["ingest", "chunk"])
    assert any(e["stage"] == "ingest_failed" for e in out["errors"])
    types = {d.metadata["source_type"] for d in read_jsonl(tmp_path / "data" / "documents.jsonl")}
    assert "md" in types and out["counts"]["chunks"] > 0


def test_failed_crawl_keeps_previous_web(tmp_path, monkeypatch):
    results = iter([
        CrawlResult([Document(page_content="Web text. " * 20, metadata={
            "source": "https://e.com/", "source_type": "web", "doc_id": "w1", "content_hash": "h1", "title": "Home"})], []),
        CrawlResult([], ["https://e.com/: ConnectError"]),
    ])

    class Fake:
        def __init__(self, cfg): pass
        async def acrawl(self): return next(results)
    monkeypatch.setattr(nodes, "WebCrawlerLoader", Fake)
    cfg = make_cfg(tmp_path, seeds=["https://e.com/"])
    run_pipeline(cfg, ["crawl"])
    out = run_pipeline(cfg, ["crawl"])
    assert any(e["stage"] == "crawl_failed" for e in out["errors"])
    assert [d.metadata["source"] for d in read_jsonl(tmp_path / "data" / "documents.jsonl")] == ["https://e.com/"]


def test_dropped_source_is_removed(tmp_path, corpus, fake_crawler):
    run_pipeline(make_cfg(tmp_path, corpus, seeds=["https://e.com/"]), ["ingest", "crawl"])
    run_pipeline(make_cfg(tmp_path, corpus), ["ingest", "crawl"])
    types = {d.metadata["source_type"] for d in read_jsonl(tmp_path / "data" / "documents.jsonl")}
    assert "web" not in types and "md" in types


def test_resume_unknown_run(tmp_path, corpus):
    with pytest.raises(ValueError, match="no run"):
        run_pipeline(make_cfg(tmp_path, corpus), ["ingest"], run_id="nope", resume=True)
