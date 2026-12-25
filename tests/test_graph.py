# tests/test_graph.py
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from ragpipe.agent.graph import handle_request
from ragpipe.config import Config
from ragpipe.embedding.embedders import EMBEDDERS
from ragpipe.graph.builder import ApprovalPending, build_ingestion_graph, run_pipeline
from ragpipe.indexing.prepare import IndexingError
from ragpipe.indexing.stores import RECORD_NAMESPACES, VECTOR_STORES, StoreHandle
from langgraph.checkpoint.sqlite import SqliteSaver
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
        def __init__(self, *args): pass
        async def acrawl(self):
            return CrawlResult([Document(page_content="Web page text about chunking. " * 5,
                                         metadata={"source": "https://e.com/", "source_type": "web",
                                                   "doc_id": "w1", "content_hash": "h", "title": "Home"})],
                               ["https://e.com/x: 404"])
    monkeypatch.setattr(nodes, "WebCrawlerLoader", Fake)

def test_topology():
    m = build_ingestion_graph().get_graph().draw_mermaid()
    for n in ["plan", "ingest_files", "crawl_web", "merge_dedupe", "chunk_recursive", "chunk_small_to_big", "validate",
              "approve_index", "embed_index"]:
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


@pytest.fixture
def slow_checkpoints(monkeypatch):
    """A slow disk: a step that starts without waiting for the last save will not find it."""
    real = SqliteSaver.put

    def put(*args, **kwargs):
        time.sleep(0.2)
        return real(*args, **kwargs)
    monkeypatch.setattr(SqliteSaver, "put", put)


def checkpoint_on_disk(cfg, run_id):
    """The values in the last saved checkpoint, without the writes still pending on it."""
    with SqliteSaver.from_conn_string(str(Path(cfg.output_dir) / "checkpoints.sqlite")) as saver:
        found = saver.get_tuple({"configurable": {"thread_id": run_id}})
    return found.checkpoint["channel_values"] if found else {}


def test_step_is_saved_before_the_next_starts(tmp_path, corpus, monkeypatch, slow_checkpoints):
    """In a new run and in a resumed one, so that a killed process loses only the step it was in."""
    cfg, saved = make_cfg(tmp_path, corpus), {}
    real_chunker, real_validate = strategies.CHUNKERS["recursive"], nodes.validate

    def on_disk(step):
        saved[step] = set(checkpoint_on_disk(cfg, "r1").get("counts", {}))

    def crash(*args):
        on_disk("chunk")
        raise RuntimeError("boom")

    def validate(state):
        on_disk("validate")
        return real_validate(state)

    monkeypatch.setattr(nodes, "validate", validate)
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", crash)
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(cfg, ["ingest", "chunk"], run_id="r1")
    assert "documents" in saved["chunk"]
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", real_chunker)
    run_pipeline(cfg, ["ingest", "chunk"], run_id="r1", resume=True)
    assert "chunks" in saved["validate"]


@pytest.mark.parametrize("later", [False, True])
def test_approval_is_saved_before_indexing_starts(tmp_path, index_backend, monkeypatch, later,
                                                  slow_checkpoints):
    """Answered at once, or by resuming the paused run."""
    cfg, saved = shrunk(tmp_path, index_backend), []
    real = nodes.embed_index_node

    def embed_index(state):
        saved.append(checkpoint_on_disk(cfg, "p1").get("approved_count"))
        return real(state)

    monkeypatch.setattr(nodes, "embed_index_node", embed_index)
    if later:
        with pytest.raises(NoAnswer):
            run_pipeline(cfg, ALL, run_id="p1", approve=no_answer)
    out = run_pipeline(cfg, ALL, run_id="p1", resume=later, approve=Recorder(True))
    assert saved == [3] and out["counts"]["index_deleted"] == 7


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
        def __init__(self, *args): pass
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


# Indexing

ALL = ["ingest", "chunk", "index"]


@pytest.fixture
def index_backend(monkeypatch):
    """A fake vector database and embedder behind the real sync and record manager."""
    pytest.importorskip("langchain_classic", reason="needs the index extra")
    pytest.importorskip("greenlet", reason="needs the index extra")
    backend = SimpleNamespace(stores={}, models=0)

    def embedder(cfg):
        backend.models += 1
        return DeterministicFakeEmbedding(size=8)

    def open_store(cfg, embeddings, namespace):
        store = backend.stores.setdefault(namespace, InMemoryVectorStore(embeddings))
        return StoreHandle(store, f"pinecone/ragpipe/gen/{namespace}")

    def records(cfg, namespace):
        return f"pinecone/ragpipe/gen/{namespace}" if backend.stores else None

    monkeypatch.setitem(EMBEDDERS, "huggingface", embedder)
    monkeypatch.setitem(VECTOR_STORES, "pinecone", open_store)
    monkeypatch.setitem(RECORD_NAMESPACES, "pinecone", records)
    backend.texts = lambda: sorted(item["text"] for store in backend.stores.values()
                                   for item in store.store.values())
    return backend


INDEX_BLOCKS = {"embedding": {"provider": "huggingface", "model": "test/fake"},
                "vector_store": {"provider": "pinecone"}}


def documents(tmp_path, n):
    """A corpus of ``n`` files, each one chunk. Calling it again keeps only the first ``n``."""
    root = tmp_path / "docs"
    root.mkdir(exist_ok=True)
    for path in root.iterdir():
        path.unlink()
    for i in range(n):
        (root / f"f{i}.txt").write_text(f"Text of document number {i}.", encoding="utf-8")
    return root


def index_cfg(tmp_path, n):
    return Config.model_validate({"ingestion": {"paths": [str(documents(tmp_path, n))]},
                                  "output_dir": str(tmp_path / "data"), **INDEX_BLOCKS})


class Recorder:
    def __init__(self, *answers, before=None):
        self.answers, self.pauses, self.before = list(answers), [], before

    def __call__(self, pause):
        self.pauses.append(pause)
        if self.before:
            self.before(len(self.pauses))
        return self.answers.pop(0)


def never(pause):
    pytest.fail(f"asked for approval: {pause}")


class NoAnswer(Exception):
    pass


def no_answer(pause):
    raise NoAnswer


def index_errors(out):
    return [e["message"] for e in out["errors"] if e["stage"] == "index_failed"]


def shrunk(tmp_path, index_backend, new=3):
    """Index 10 chunks, then return a config whose next chunk step gives ``new``."""
    run_pipeline(index_cfg(tmp_path, 10), ALL)
    assert len(index_backend.texts()) == 10
    return index_cfg(tmp_path, new)


def forbid_chunking(monkeypatch):
    monkeypatch.setattr(nodes, "ingest_files", lambda cfg: pytest.fail("re-ingested"))
    monkeypatch.setattr(nodes, "run_chunking", lambda *a: pytest.fail("re-chunked"))


def test_shrink_approved(tmp_path, index_backend):
    cfg, approve = shrunk(tmp_path, index_backend), Recorder(True)
    out = run_pipeline(cfg, ALL, approve=approve)
    assert approve.pauses == [{"recorded": 10, "new": 3, "namespace": "recursive"}]
    assert out["counts"]["index_deleted"] == 7 and len(index_backend.texts()) == 3
    assert not index_errors(out) and "__interrupt__" not in out


def test_shrink_declined(tmp_path, index_backend):
    cfg = shrunk(tmp_path, index_backend)
    before, models = index_backend.texts(), index_backend.models
    out = run_pipeline(cfg, ALL, approve=Recorder(False))
    assert "not approved" in index_errors(out)[0]
    assert index_backend.texts() == before and index_backend.models == models


def test_shrink_without_approver(tmp_path, index_backend):
    cfg = shrunk(tmp_path, index_backend)
    before = index_backend.texts()
    out = run_pipeline(cfg, ALL)
    assert "allow_shrink" in index_errors(out)[0] and "__interrupt__" not in out
    assert index_backend.texts() == before


def test_approval_is_for_the_shown_count(tmp_path, index_backend):
    cfg = shrunk(tmp_path, index_backend)
    chunks = tmp_path / "data" / "chunks.jsonl"

    def drop_a_chunk(call):
        if call == 1:
            chunks.write_text("".join(chunks.read_text().splitlines(True)[:-1]))

    approve = Recorder(True, False, before=drop_a_chunk)
    before = index_backend.texts()
    out = run_pipeline(cfg, ALL, approve=approve)
    assert [p["new"] for p in approve.pauses] == [3, 2]
    assert index_errors(out) and index_backend.texts() == before


def test_approval_cannot_empty_the_index(tmp_path, index_backend):
    cfg = shrunk(tmp_path, index_backend)
    before = index_backend.texts()
    (tmp_path / "data" / "chunks.jsonl").write_text("")
    out = run_pipeline(cfg, ["index"], approve=never)
    assert "no chunks" in index_errors(out)[0] and index_backend.texts() == before


def test_paused_run_resumes_later(tmp_path, index_backend, monkeypatch):
    cfg = shrunk(tmp_path, index_backend)
    before = index_backend.texts()
    with pytest.raises(NoAnswer):
        run_pipeline(cfg, ALL, run_id="p1", approve=no_answer)
    forbid_chunking(monkeypatch)
    with pytest.raises(ApprovalPending):
        run_pipeline(cfg, ALL, run_id="p1", resume=True)
    assert index_backend.texts() == before
    approve = Recorder(True)
    out = run_pipeline(cfg, ALL, run_id="p1", resume=True, approve=approve)
    assert approve.pauses == [{"recorded": 10, "new": 3, "namespace": "recursive"}]
    assert out["counts"]["index_deleted"] == 7 and len(index_backend.texts()) == 3


def test_normal_run_never_asks(tmp_path, index_backend):
    for _ in range(2):
        out = run_pipeline(index_cfg(tmp_path, 4), ALL, approve=never)
    assert out["counts"]["index_skipped"] == 4 and out["counts"]["index_added"] == 0


def test_run_indexes_after_validate(tmp_path, index_backend, monkeypatch):
    order = []
    real_validate, real_open = nodes.validate_chunks, VECTOR_STORES["pinecone"]
    monkeypatch.setattr(nodes, "validate_chunks", lambda *a: order.append("validate") or real_validate(*a))
    monkeypatch.setitem(VECTOR_STORES, "pinecone", lambda *a: order.append("index") or real_open(*a))
    out = run_pipeline(index_cfg(tmp_path, 3), ALL)
    assert order == ["validate", "index"]
    assert (out["counts"]["index_added"], out["counts"]["index_skipped"],
            out["counts"]["index_deleted"]) == (3, 0, 0)


@pytest.mark.parametrize("approve", [None, never])
def test_validation_errors_block_index(tmp_path, index_backend, monkeypatch, approve):
    monkeypatch.setattr(nodes, "validate_chunks", lambda *a: ["bad chunk"])
    out = run_pipeline(index_cfg(tmp_path, 3), ALL, approve=approve)
    assert "index_added" not in out["counts"]
    assert index_backend.models == 0 and index_backend.stores == {}


def test_index_only_reuses_chunks(tmp_path, index_backend, monkeypatch):
    cfg = index_cfg(tmp_path, 3)
    run_pipeline(cfg, ["ingest", "chunk"])
    assert index_backend.models == 0
    forbid_chunking(monkeypatch)
    out = run_pipeline(cfg, ["index"])
    assert out["counts"] == {"index_added": 3, "index_skipped": 0, "index_deleted": 0}


def test_resume_after_index_failure(tmp_path, index_backend, monkeypatch):
    good = EMBEDDERS["huggingface"]
    monkeypatch.setitem(EMBEDDERS, "huggingface",
                        lambda cfg: (_ for _ in ()).throw(RuntimeError("boom")))
    cfg = index_cfg(tmp_path, 3)
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(cfg, ALL, run_id="r1")
    monkeypatch.setitem(EMBEDDERS, "huggingface", good)
    forbid_chunking(monkeypatch)
    out = run_pipeline(cfg, ALL, run_id="r1", resume=True)
    assert out["counts"]["index_added"] == 3


def test_resume_without_a_terminal_never_pauses(tmp_path, index_backend, monkeypatch):
    cfg = shrunk(tmp_path, index_backend)
    before = index_backend.texts()
    real = strategies.CHUNKERS["recursive"]
    monkeypatch.setitem(strategies.CHUNKERS, "recursive",
                        lambda d, c: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        run_pipeline(cfg, ALL, run_id="r1", approve=never)
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", real)
    out = run_pipeline(cfg, ALL, run_id="r1", resume=True)
    assert "allow_shrink" in index_errors(out)[0] and "__interrupt__" not in out
    assert index_backend.texts() == before


@pytest.mark.parametrize("error,attempts", [
    (ConnectionError("reset"), 3), (TimeoutError("slow"), 3),
    (IndexingError("bad chunk"), 1), (ValueError("bad value"), 1), (RuntimeError("boom"), 1),
])
def test_only_network_errors_are_retried(tmp_path, index_backend, monkeypatch, error, attempts):
    calls = []

    def failing(cfg):
        calls.append(1)
        raise error

    monkeypatch.setitem(EMBEDDERS, "huggingface", failing)
    cfg = index_cfg(tmp_path, 2)
    if isinstance(error, IndexingError):
        assert index_errors(run_pipeline(cfg, ALL)) == ["bad chunk"]
    else:
        with pytest.raises(type(error)):
            run_pipeline(cfg, ALL)
    assert len(calls) == attempts


def test_network_error_classes():
    import httpx
    import requests
    import urllib3

    for error in [httpx.ConnectError("x"), requests.ConnectionError("x"),
                  requests.Timeout("x"), urllib3.exceptions.ProtocolError("x"),
                  urllib3.exceptions.MaxRetryError(None, "/")]:
        assert nodes.is_network_error(error), error
    for error in [OSError("disk"), KeyError("x"), requests.HTTPError("x"), Exception("x")]:
        assert not nodes.is_network_error(error), error


def test_pinecone_errors_retried_only_when_temporary():
    exceptions = pytest.importorskip("pinecone.exceptions")
    assert nodes.is_network_error(exceptions.ServiceException(status=503))
    assert nodes.is_network_error(exceptions.PineconeApiException(status=429))
    for error in [exceptions.UnauthorizedException(status=401),
                  exceptions.PineconeApiException(status=400),
                  exceptions.PineconeApiTypeError("x")]:
        assert not nodes.is_network_error(error), error


def test_phase1_run_imports_no_index_packages(tmp_path, corpus):
    path = tmp_path / "c.yaml"
    path.write_text(f"ingestion: {{paths: ['{corpus}']}}\noutput_dir: '{tmp_path / 'data'}'\n")
    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from ragpipe.cli import app\n"
        "r = CliRunner().invoke(app, ['run', '-c', sys.argv[1]])\n"
        "assert r.exit_code == 0 and 'index' not in r.output, r.output\n"
        "bad = {'pinecone', 'langchain_pinecone', 'langchain_classic', 'langchain_chroma',\n"
        "       'chromadb', 'torch', 'sentence_transformers', 'langchain_huggingface', 'greenlet'}\n"
        "found = sorted(bad & {m.split('.')[0] for m in sys.modules})\n"
        "assert not found and 'ragpipe.indexing.pipeline' not in sys.modules, found\n"
    )
    done = subprocess.run([sys.executable, "-c", code, str(path)], capture_output=True,
                          text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr


# Conditional crawling

PAGES = {"/": ("Home", ["/a", "/hub"]), "/a": ("A", []), "/hub": ("", ["/b"]), "/b": ("B", [])}


@pytest.fixture
def web():
    """A small site that answers 304 to a current ETag; ``web.down`` makes every page fail."""
    state = SimpleNamespace(down=set(), log=[])

    def serve(request):
        path = request.url.path
        state.log.append(str(request.url))
        if path in state.down or "*" in state.down:
            raise httpx.ConnectError("down")
        title, links = PAGES[path]
        etag = f'"{path}:{title}"'
        if request.headers.get("If-None-Match") == etag:
            return httpx.Response(304)
        a = "".join(f"<a href='{link}'>{'x' if title else ''}</a>" for link in links)
        text = f"<p>{title}. {'Retrieval needs good chunks. ' * 8}</p>" if title else ""
        return httpx.Response(200, headers={"Content-Type": "text/html", "ETag": etag}, text=(
            f"<html><head><title>{title}</title></head><body><article>{text}{a}</article></body></html>"))

    with respx.mock(assert_all_called=False) as router:
        router.get("https://e.com/robots.txt").respond(404)
        router.route(host="e.com").mock(side_effect=serve)
        yield state


def web_cfg(tmp_path, **extra):
    return Config.model_validate({"crawling": {"seeds": ["https://e.com/"], "delay_s": 0, "retries": 0},
                                  "output_dir": str(tmp_path / "data"), **extra})


def web_rows(tmp_path):
    return [(d.page_content, {k: v for k, v in d.metadata.items() if k != "fetched_at"})
            for d in read_jsonl(tmp_path / "data" / "documents.web.jsonl")]


def saved(tmp_path):
    return [(tmp_path / "data" / name).read_bytes()
            for name in ("documents.web.jsonl", "crawl_cache.json")]


def test_second_crawl_gives_the_same_documents(tmp_path, web):
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    first = web_rows(tmp_path)
    out = run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert web_rows(tmp_path) == first and len(first) == 3 and not out["errors"]


def test_second_crawl_embeds_nothing(tmp_path, web, index_backend):
    cfg = web_cfg(tmp_path, **INDEX_BLOCKS)
    stages = ["crawl", "chunk", "index"]
    assert run_pipeline(cfg, stages)["counts"]["index_added"] == 3
    counts = run_pipeline(cfg, stages)["counts"]
    assert (counts["index_added"], counts["index_deleted"]) == (0, 0)


def test_all_pages_failed_is_crawl_failed(tmp_path, web):
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    before = saved(tmp_path)
    web.down.add("*")
    out = run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert [e["stage"] for e in out["errors"]].count("crawl_failed") == 1
    assert saved(tmp_path) == before and out["counts"]["documents"] == 3


def test_partly_failed_crawl_is_not_a_failure(tmp_path, web):
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    web.down.add("/")
    out = run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert {e["stage"] for e in out["errors"]} == {"crawl"} and out["counts"]["documents"] == 3


def test_cache_written_after_documents(tmp_path, web, monkeypatch):
    order = []
    real_write, real_save = nodes.write_jsonl, nodes.CrawlCache.save
    monkeypatch.setattr(nodes, "write_jsonl", lambda p, d: order.append(p.name) or real_write(p, d))
    monkeypatch.setattr(nodes.CrawlCache, "save",
                        lambda self, p: order.append(p.name) or real_save(self, p))
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert order[:2] == ["documents.web.jsonl", "crawl_cache.json"]


def test_crash_between_documents_and_cache(tmp_path, web, monkeypatch):
    """New documents beside the old cache: the old validators must not vouch for them."""
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    first, real_save = web_rows(tmp_path), nodes.CrawlCache.save

    def crash(self, path):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setitem(PAGES, "/a", ("A changed", []))
        m.setattr(nodes.CrawlCache, "save", crash)
        with pytest.raises(KeyboardInterrupt):
            run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert nodes.CrawlCache.save is real_save and web_rows(tmp_path) != first
    run_pipeline(web_cfg(tmp_path), ["crawl"])  # the server is back on the version the cache knows
    assert web_rows(tmp_path) == first


@pytest.mark.parametrize("name", ["documents.web.jsonl", "crawl_cache.json"])
def test_damaged_crawl_files_are_refetched(tmp_path, web, name):
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    first = web_rows(tmp_path)
    (tmp_path / "data" / name).write_text("{broken")
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    assert web_rows(tmp_path) == first


def test_dropped_web_source_removes_the_cache(tmp_path, web, corpus):
    run_pipeline(web_cfg(tmp_path), ["crawl"])
    run_pipeline(make_cfg(tmp_path, corpus), ["ingest"])
    assert not (tmp_path / "data" / "crawl_cache.json").exists()


def test_agent_crawl_keeps_cached_links_inside_allowed_hosts(tmp_path, web, monkeypatch):
    monkeypatch.setenv("RAGPIPE_ALLOWED_HOSTS", "e.com")
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path))
    payload = json.dumps({**web_cfg(tmp_path).model_dump(mode="json", include={"crawling", "output_dir"}),
                          "stages": ["crawl"]})
    assert handle_request(payload)["status"] == "ok"
    cache = tmp_path / "data" / "crawl_cache.json"
    data = json.loads(cache.read_text())
    data["https://e.com/"]["links"].append("http://169.254.169.254/secret")
    cache.write_text(json.dumps(data))
    web.down.add("/")
    web.log.clear()
    result = handle_request(payload)
    assert result["status"] == "ok" and result["counts"]["documents"] == 3
    assert all(url.startswith("https://e.com/") for url in web.log)
