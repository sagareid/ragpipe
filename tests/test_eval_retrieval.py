"""Scoring search against labelled passages, the report, and `ragpipe eval retrieval`."""

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from test_eval_dataset import setup, snippet
from test_rerank import plain_model
from typer.testing import CliRunner

from ragpipe.agent.graph import graph as agent_graph
from ragpipe.cli import app
from ragpipe.config import RerankConfig
from ragpipe.embedding.embedders import EMBEDDERS
from ragpipe.evaluation import legalbench, retrieval
from ragpipe.evaluation.legalbench import EvalItem, GoldSpan
from ragpipe.evaluation.retrieval import (EvaluationStopped, evaluate, limit_items,
                                          score_retrieval, write_report)
from ragpipe.indexing import stores
from ragpipe.lock import output_lock
from ragpipe.query.retrieve import Source

runner = CliRunner()
KEY = "pcsk-fake-pinecone-0009"


def source(start, end, name="a.txt"):
    return Source(text="x" * (end - start), source=name, title=name, start_index=start,
                  score=1.0, chunk_ids=[f"{name}:{start}"])


def item(*spans, id="i", benchmark="set", question="q"):
    return EvalItem(id=id, question=question, benchmark=benchmark, spans=[
        GoldSpan(source=name, start=start, end=end, text="x" * (end - start))
        for name, start, end in spans])


# Scoring


def test_exact_match():
    scores = score_retrieval([source(10, 60)], item(("a.txt", 10, 60)))
    assert scores == {"recall": 1.0, "precision": 1.0, "hit": 1.0, "mrr": 1.0}


def test_half_overlap():
    scores = score_retrieval([source(50, 150)], item(("a.txt", 0, 100)))
    assert scores == {"recall": 0.5, "precision": 0.5, "hit": 1.0, "mrr": 1.0}


def test_overlapping_passages_not_double_counted():
    # Retrieved covers 0-150 once; gold covers 50-100 once, though labelled twice.
    scores = score_retrieval([source(0, 100), source(50, 150), source(0, 100)],
                             item(("a.txt", 50, 100), ("a.txt", 60, 90)))
    assert scores["recall"] == 1.0
    assert scores["precision"] == pytest.approx(50 / 150)


def test_nothing_retrieved():
    scores = score_retrieval([], item(("a.txt", 0, 100)))
    assert scores == {"recall": 0.0, "precision": 0.0, "hit": 0.0, "mrr": 0.0}


def test_same_position_in_another_source_does_not_count():
    scores = score_retrieval([source(0, 100, "b.txt")], item(("a.txt", 0, 100)))
    assert scores == {"recall": 0.0, "precision": 0.0, "hit": 0.0, "mrr": 0.0}


def test_passages_that_only_touch_do_not_overlap():
    assert score_retrieval([source(100, 200)], item(("a.txt", 0, 100)))["hit"] == 0.0


def test_mrr_uses_the_first_overlapping_passage():
    scores = score_retrieval([source(500, 600), source(0, 100, "b.txt"), source(90, 190),
                              source(0, 90)], item(("a.txt", 0, 100)))
    assert scores["mrr"] == pytest.approx(1 / 3)


def test_scores_over_several_sources():
    scores = score_retrieval([source(0, 10, "b.txt"), source(0, 30)],
                             item(("a.txt", 0, 10), ("b.txt", 5, 35)))
    assert scores["recall"] == pytest.approx((10 + 5) / 40)
    assert scores["precision"] == pytest.approx(15 / 40)


# The sample for --limit


def pool(privacy=10, contract=30):
    return ([item(("a.txt", 0, 1), id=f"p{i}", benchmark="privacy_qa") for i in range(privacy)]
            + [item(("a.txt", 0, 1), id=f"c{i}", benchmark="contractnli")
               for i in range(contract)])


def test_limit_is_a_fixed_sample_of_both_benchmarks():
    sample = limit_items(pool(), 6, seed=7)
    assert Counter(i.benchmark for i in sample) == {"privacy_qa": 3, "contractnli": 3}
    assert [i.id for i in limit_items(pool(), 6, seed=7)] == [i.id for i in sample]
    assert {i.id for i in sample} != {f"p{n}" for n in range(3)} | {f"c{n}" for n in range(3)}
    assert [i.id for i in limit_items(pool(), 6, seed=8)] != [i.id for i in sample]


def test_limit_beyond_a_small_benchmark():
    sample = limit_items(pool(2, 30), 10, seed=7)
    assert Counter(i.benchmark for i in sample) == {"privacy_qa": 2, "contractnli": 8}
    assert len(limit_items(pool(2, 3), 99, seed=7)) == 5


# A whole evaluation, with a store that returns fixed chunks


class FixedStore:
    """Returns, for each question, the chunks given for it. ``fail`` runs before each search."""

    def __init__(self, answers, fail=None):
        self.answers, self.fail, self.calls = answers, fail, []

    def similarity_search_with_score(self, query, k=4, **kwargs):
        self.calls.append((query, k, kwargs))
        if self.fail:
            self.fail(len(self.calls))
        return self.answers.get(query, [])[:k]


ALPHA = "Alpha clause about fees. " * 4 + "\n"
BETA = "Beta clause about data. " * 4 + "\n"


def chunk(tmp_path, name, text, start=0):
    path = str((tmp_path / "corpus" / name).resolve())
    return (Document(page_content=text, metadata={
        "chunk_id": f"{name}:{start}", "source": path, "title": name, "start_index": start}), 0.9)


@pytest.fixture
def bench(tmp_path):
    """Two benchmarks, one question of each that search answers or misses, and one skipped."""
    cfg = setup(tmp_path, {"one/a.txt": ALPHA, "two/b.txt": BETA}, {
        "one": [("fees?", [snippet(ALPHA, "one/a.txt", "Alpha clause")]),
                ("lost?", [{**snippet(ALPHA, "one/a.txt", "Alpha"), "file_path": "one/no.txt"}])],
        "two": [("data?", [snippet(BETA, "two/b.txt", "Beta clause")])]})
    cfg = cfg.model_copy(update={
        "embedding": {"provider": "huggingface", "model": "test/fake"},
        "vector_store": {"provider": "pinecone"}})
    cfg = type(cfg).model_validate(cfg.model_dump(mode="json", warnings=False))
    store = FixedStore({"fees?": [chunk(tmp_path, "one/a.txt", "Alpha clause")]})
    return SimpleNamespace(cfg=cfg, store=store, tmp_path=tmp_path)


def run(bench, **options):
    items, skipped = legalbench.load_items(bench.cfg)
    return evaluate(bench.cfg, bench.store, items, skipped, **options)


def test_report_contents(bench):
    report = run(bench)

    assert report["items"] == 2 and report["skipped"] == 1
    assert "lost?" in report["skipped_reasons"][0]
    assert report["limit"] is None and report["limited"] is False
    assert datetime.fromisoformat(report["created_at"]).tzinfo is not None
    assert report["benchmarks"] == ["one", "two"]
    assert report["chunking"]["strategy"] == "recursive"
    assert report["chunking"]["params"]["chunk_size"] == 800
    assert report["retrieval"] == {"k": 20, "max_sources": 5, "filter": {}, "mode": "dense",
                                   "rerank": None}
    assert (report["search_mode"], report["reranker"]) == ("dense", None)
    assert report["median_seconds_per_question"] >= 0
    assert report["namespace"] == "recursive"
    assert report["embedding_model"] == "test/fake"
    assert report["vector_store"] == {"provider": "pinecone", "index": "ragpipe"}
    fees, data = report["questions"]
    assert (fees["question"], fees["benchmark"], data["benchmark"]) == ("fees?", "one", "two")
    assert fees["id"] != data["id"]
    assert fees["scores"] == {"recall": 1.0, "precision": 1.0, "hit": 1.0, "mrr": 1.0}
    assert data["scores"] == {"recall": 0.0, "precision": 0.0, "hit": 0.0, "mrr": 0.0}
    half = {"recall": 0.5, "precision": 0.5, "hit": 0.5, "mrr": 0.5}
    assert report["averages"]["overall"] == half
    assert report["averages"]["benchmarks"]["one"] == {"items": 1, **fees["scores"]}
    assert report["averages"]["benchmarks"]["two"] == {"items": 1, **data["scores"]}
    assert [q for q, _, _ in bench.store.calls] == ["fees?", "data?"]


def test_one_searcher_and_models_loaded_once(bench, monkeypatch):
    pytest.importorskip("rank_bm25")
    from ragpipe.io import write_jsonl
    from ragpipe.query import rerank
    from ragpipe.query.keyword import KeywordIndex

    write_jsonl(bench.cfg.output_dir / "chunks.jsonl", [])
    loads, real = [], KeywordIndex.from_dir
    monkeypatch.setattr(KeywordIndex, "from_dir",
                        lambda *args: loads.append("keyword") or real(*args))
    model = plain_model(lambda pairs, **kwargs: [1.0] * len(pairs))
    monkeypatch.setattr(rerank, "_load_model",
                        lambda cfg, device: loads.append("reranker") or model)
    built, init = [], retrieval.Searcher.__init__
    monkeypatch.setattr(retrieval.Searcher, "__init__",
                        lambda self, *args: built.append(self) or init(self, *args))
    bench.cfg.retrieval.mode = "hybrid"
    bench.cfg.retrieval.rerank = RerankConfig(model="some/reranker")
    report = run(bench)
    assert loads == ["keyword", "reranker"] and len(built) == 1
    assert (report["search_mode"], report["reranker"]) == ("hybrid", "some/reranker")
    assert report["averages"]["overall"]["hit"] == 0.5


def test_seconds_leave_out_model_loading_and_retry_waits(bench, monkeypatch):
    from ragpipe.query import rerank

    now = [0.0]

    def spend(seconds):
        now[0] += seconds

    def load(cfg, device):
        spend(1000)
        return plain_model(lambda pairs, **kwargs: spend(2) or [1.0] * len(pairs))

    def fail(call):
        spend(100 if call == 1 else 1)  # the first try fails after a long time
        if call == 1:
            raise ConnectionError("reset")

    monkeypatch.setattr(retrieval, "_clock", lambda: now[0])
    monkeypatch.setattr(retrieval, "_sleep", spend)
    monkeypatch.setattr(rerank, "_load_model", load)
    bench.store.fail = fail
    bench.cfg.retrieval.rerank = RerankConfig()
    # "fees?" takes 1 to search and 2 to rerank; "data?" finds nothing, so 1.
    assert run(bench)["median_seconds_per_question"] == 2.0


def test_limited_report_says_so(bench):
    report = run(bench, limit=1)
    assert (report["limit"], report["limited"], report["items"]) == (1, True, 1)
    assert report["seed"] == 7 and report["skipped"] == 1


def test_fixed_namespace_in_report(bench):
    bench.cfg.vector_store.namespace_from_strategy = False
    bench.cfg.vector_store.namespace = "mine"
    assert run(bench)["namespace"] == "mine"


def test_progress_reported(bench):
    seen = []
    run(bench, progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 2), (2, 2)]


def test_no_question_to_score_is_an_error(bench):
    with pytest.raises(ValueError, match="no question"):
        evaluate(bench.cfg, bench.store, [], ["set: 'q': gone"])


def test_search_that_finds_nothing_at_all_is_an_error(bench):
    bench.store.answers = {}
    with pytest.raises(ValueError, match="retrieval.filter"):
        run(bench)


def test_index_of_other_documents_is_an_error(bench):
    doc, score = chunk(bench.tmp_path, "one/a.txt", "Alpha clause")
    doc.metadata["source"] = "/elsewhere/a.txt"
    bench.store.answers = {"fees?": [(doc, score)]}
    with pytest.raises(ValueError, match="ragpipe index"):
        run(bench)


def test_stale_index_is_an_error(bench):
    bench.store.answers = {"fees?": [chunk(bench.tmp_path, "one/a.txt", "Alpha clause", start=3)]}
    with pytest.raises(ValueError, match="does not match documents.jsonl"):
        run(bench)


@pytest.fixture
def no_wait(monkeypatch):
    waits = []
    monkeypatch.setattr(retrieval, "_sleep", waits.append)
    return waits


def test_short_network_error_is_retried(bench, no_wait):
    def fail(call):
        if call in (1, 2):
            raise ConnectionError("reset")

    bench.store.fail = fail
    assert run(bench)["averages"]["overall"]["hit"] == 0.5
    assert len(no_wait) == 2 and len(bench.store.calls) == 4


@pytest.mark.parametrize("error,calls", [(ConnectionError("down"), 5), (RuntimeError("401"), 2)])
def test_failure_partway_stops_the_evaluation(bench, no_wait, error, calls):
    def fail(call):
        if call >= 2:
            raise error

    bench.store.fail = fail
    with pytest.raises(EvaluationStopped, match="question 2 of 2.*no report"):
        run(bench)
    assert len(bench.store.calls) == calls  # only network errors are retried


def test_two_reports_in_one_instant_are_both_kept(tmp_path, monkeypatch):
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 25, 13, 0, 0, tzinfo=timezone.utc)

    monkeypatch.setattr(retrieval, "datetime", Frozen)
    paths = [write_report({"n": n}, tmp_path) for n in range(3)]
    assert len(set(paths)) == 3
    assert [json.loads(p.read_text())["n"] for p in paths] == [0, 1, 2]
    assert all(p.parent == tmp_path / "eval" and p.name.startswith("retrieval-20261225")
               and p.suffix == ".json" for p in paths)
    assert sorted((tmp_path / "eval").iterdir()) == sorted(paths)


@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
def test_interrupted_write_leaves_nothing(tmp_path, monkeypatch, error):
    def fail(*args):
        raise error

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(error):
        write_report({"n": 1}, tmp_path)
    assert list((tmp_path / "eval").iterdir()) == []


def test_report_holds_no_key(tmp_path, monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", KEY)
    path = write_report({"reason": f"sent {KEY}"}, tmp_path)
    assert KEY not in path.read_text() and "[masked]" in path.read_text()


# The command


def config_file(bench, extra=""):
    cfg = bench.cfg
    path = bench.tmp_path / "eval.yaml"
    path.write_text(
        f"output_dir: '{cfg.output_dir}'\n"
        "embedding: {provider: huggingface, model: test/fake}\n"
        "vector_store: {provider: pinecone}\n"
        f"evaluation:\n  benchmarks: {json.dumps([str(p) for p in cfg.evaluation.benchmarks])}\n"
        f"  corpus_root: '{cfg.evaluation.corpus_root}'\n{extra}")
    return str(path)


@pytest.fixture
def command(bench, monkeypatch):
    """The command with a fixed store in place of Pinecone. Records how often it was opened."""
    bench.opened = []

    def read(cfg, namespace):
        bench.opened.append((cfg, namespace))
        return bench.store

    monkeypatch.chdir(bench.tmp_path)  # no .env here
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [], "chroma": []})
    monkeypatch.setitem(stores.STORE_READERS, "pinecone", read)
    monkeypatch.setenv("PINECONE_API_KEY", KEY)
    return bench


def snapshot(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in Path(folder).rglob("*")
            if p.is_file()}


def reports(bench):
    return sorted((bench.tmp_path / "data" / "eval").glob("*"))


def test_eval_command(command):
    before = snapshot(command.tmp_path / "data")

    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command)])

    assert r.exit_code == 0, r.output
    [path] = reports(command)
    report = json.loads(path.read_text())
    assert report["items"] == 2 and report["skipped"] == 1
    for wanted in ("2/2", "recall", "precision", "mrr", "overall", "one", "two", "skipped: 1",
                   "lost?", str(path), "search: dense", "reranker: none",
                   "median seconds per question"):
        assert wanted in r.output, r.output
    assert KEY not in r.output + path.read_text()
    assert len(command.opened) == 1  # the store is opened once, not per question
    after = snapshot(command.tmp_path / "data")
    assert {name: data for name, data in after.items() if not name.startswith("eval/")} == before


def test_eval_hybrid_without_chunks_exits_2(command):
    pytest.importorskip("rank_bm25")
    before = snapshot(command.tmp_path / "data")
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command), "--search", "hybrid"])
    assert r.exit_code == 2 and "run `ragpipe chunk` first" in r.output, r.output
    assert not reports(command) and snapshot(command.tmp_path / "data") == before


def test_eval_command_options(command):
    args = ["eval", "retrieval", "-c", config_file(command), "--strategy", "small_to_big",
            "--set", "retrieval.max_sources=2", "--limit", "1"]
    command.store.answers = {q: [chunk(command.tmp_path, "one/a.txt", "Alpha clause")]
                             for q in ("fees?", "data?")}
    r = runner.invoke(app, args)
    assert r.exit_code == 0, r.output
    [(cfg, namespace)] = command.opened
    assert namespace == "small_to_big" and cfg.retrieval.max_sources == 2
    report = json.loads(reports(command)[0].read_text())
    assert (report["limit"], report["items"], report["namespace"]) == (1, 1, "small_to_big")
    assert "limited to 1" in r.output


def test_eval_does_not_need_the_output_lock(command):
    config = config_file(command)
    with output_lock(command.tmp_path / "data"):
        assert runner.invoke(app, ["eval", "retrieval", "-c", config]).exit_code == 0


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_limit_below_one_refused(command, limit):
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command), "--limit", limit])
    assert r.exit_code == 2 and not command.opened and not reports(command)


@pytest.mark.parametrize("problem,message", [
    ("evaluation", "evaluation block"), ("blocks", "vector_store"), ("benchmark", "one.json"),
    ("corpus", "corpus_root"), ("documents", "documents.jsonl"),
    ("key", "PINECONE_API_KEY is not set"), ("index", "ragpipe index"), ("config", "Invalid"),
])
def test_eval_errors_exit_2(command, monkeypatch, problem, message):
    config, extra = config_file(command), []
    if problem == "evaluation":
        extra = ["--set", "evaluation=null"]
    elif problem == "blocks":
        extra = ["--set", "embedding=null", "--set", "vector_store=null"]
    elif problem == "benchmark":
        command.cfg.evaluation.benchmarks[0].unlink()
    elif problem == "corpus":
        extra = ["--set", "evaluation.corpus_root=/no/such/folder"]
    elif problem == "documents":
        (command.tmp_path / "data" / "documents.jsonl").unlink()
    elif problem == "key":
        monkeypatch.delenv("PINECONE_API_KEY")
    elif problem == "index":
        extra = ["--set", "vector_store.provider=chroma"]
    elif problem == "config":
        extra = ["--set", "evaluation.benchmarks=[]"]
    r = runner.invoke(app, ["eval", "retrieval", "-c", config, *extra])
    assert r.exit_code == 2 and message in r.output and "Traceback" not in r.output, r.output
    assert KEY not in r.output and not reports(command)


def test_eval_network_failure_writes_no_report(command, no_wait):
    def fail(call):
        if call == 2:
            command.store.fail = fail_always
            fail_always(call)

    def fail_always(call):
        raise ConnectionError(f"lost, key {KEY}")

    command.store.fail = fail
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command)])
    assert r.exit_code == 1, r.output
    assert "question 2 of 2" in r.output and "no report" in r.output
    assert KEY not in r.output and "Traceback" not in r.output
    assert not reports(command)


def test_opening_the_store_is_retried(command, monkeypatch, no_wait):
    attempts = []

    def read(cfg, namespace):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("reset")
        return command.store

    monkeypatch.setitem(stores.STORE_READERS, "pinecone", read)
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command)])
    assert r.exit_code == 0 and len(attempts) == 3, r.output


def test_store_that_stays_unreachable_is_a_clear_error(command, monkeypatch, no_wait):
    def read(cfg, namespace):
        raise ConnectionError(f"down, key {KEY}")

    monkeypatch.setitem(stores.STORE_READERS, "pinecone", read)
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command)])
    assert r.exit_code == 1 and "cannot open the index" in r.output, r.output
    assert KEY not in r.output and "Traceback" not in r.output and not reports(command)


def test_ctrl_c_leaves_no_report(command):
    def fail(call):
        if call == 2:
            raise KeyboardInterrupt

    command.store.fail = fail
    r = runner.invoke(app, ["eval", "retrieval", "-c", config_file(command)])
    assert r.exit_code != 0 and not reports(command)


def test_eval_is_a_command_group():
    r = runner.invoke(app, ["eval", "--help"])
    assert r.exit_code == 0 and "retrieval" in r.output


def test_eval_on_real_chroma(bench, monkeypatch):
    pytest.importorskip("langchain_chroma")
    from chromadb.api.client import SharedSystemClient

    from test_retrieve import Words

    SharedSystemClient.clear_system_cache()
    model = Words()
    monkeypatch.setitem(EMBEDDERS, "huggingface", lambda cfg: model)
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [], "chroma": []})
    bench.cfg.vector_store.provider = "chroma"
    handle = stores.VECTOR_STORES["chroma"](bench.cfg, model, "recursive")
    doc, _ = chunk(bench.tmp_path, "one/a.txt", "Alpha clause")
    doc.metadata["source_type"] = "txt"
    handle.store.add_documents([doc], ids=["1"])
    bench.cfg.retrieval.filter = {"source_type": "txt"}

    bench.store = stores.open_store(bench.cfg)
    report = run(bench)

    assert report["averages"]["benchmarks"]["one"]["recall"] == 1.0
    assert report["averages"]["benchmarks"]["two"]["recall"] == 0.0
    SharedSystemClient.clear_system_cache()


# Agent callers


def test_agent_cannot_reach_evaluation(monkeypatch, tmp_path, corpus):
    for module, name in ((legalbench, "load_items"), (retrieval, "evaluate")):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: pytest.fail("evaluated"))
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    payload = {"ingestion": {"paths": [str(corpus)]}, "output_dir": str(tmp_path / "data" / "run"),
               "evaluation": {"benchmarks": ["/etc/shadow"], "corpus_root": "/root"}}
    out = agent_graph.invoke({"messages": [{"role": "user", "content": json.dumps(payload)}]})
    reply = json.loads(out["messages"][-1].content)
    assert reply["status"] == "ok" and "chunks" in reply["counts"], reply
    assert not (tmp_path / "data" / "run" / "eval").exists()

    payload["stages"] = ["eval"]
    out = agent_graph.invoke({"messages": [{"role": "user", "content": json.dumps(payload)}]})
    assert json.loads(out["messages"][-1].content)["status"] == "error"


def test_an_old_index_stops_the_evaluation(bench):
    bench.cfg.chunking.strategy = "small_to_big"
    bench.cfg.chunking.title_in_chunks = True
    with pytest.raises(ValueError, match="built without titles"):
        run(bench)
    assert len(bench.store.calls) == 1  # not retried
