"""Reranking candidates with a cross-encoder, here a fake one."""

import logging
import math
import sys

import pytest
from langchain_core.documents import Document
from test_retrieve import (INDEX_BLOCKS_FOR_AGENT, FakeStore, chunk, child, config,
                           forbid_models)

from ragpipe.agent.graph import graph as agent_graph
from ragpipe.config import RerankConfig
from ragpipe.query import rerank
from ragpipe.query.rerank import Reranker
from ragpipe.query.retrieve import Searcher, retrieve


class FakeTokenizer:
    """One token per word."""

    model_max_length = 12

    def __call__(self, first, second, **kwargs):
        return {"input_ids": f"{first} {second}".split()}


class FakeModel:
    """Scores a pair by how often the text says "apple"."""

    max_length = 12

    def __init__(self, score=None):
        self.pairs, self.calls = [], 0
        self.tokenizer = FakeTokenizer()
        self.score = score or (lambda text: text.count("apple") - 1.0)

    def predict(self, pairs, batch_size=32, show_progress_bar=None):
        self.calls += 1
        self.pairs += pairs
        return [self.score(text) for _, text in pairs]


def plain_model(predict):
    """A model with no limit of its own to speak of, scoring pairs with ``predict``."""
    fake = FakeModel()
    fake.max_length, fake.predict = None, predict
    fake.tokenizer.model_max_length = 10**30
    return fake


@pytest.fixture
def model(monkeypatch):
    """The fake model in place of the real one, with the devices it was loaded on."""
    fake = FakeModel()
    fake.loads = []
    monkeypatch.setattr(rerank, "_load_model",
                        lambda cfg, device: fake.loads.append(device) or fake)
    return fake


def on(tmp_path, **retrieval):
    return config(tmp_path, retrieval={"rerank": {}, **retrieval})


def test_defaults():
    assert RerankConfig().model_dump() == {
        "model": "cross-encoder/ms-marco-MiniLM-L6-v2", "device": "cpu", "batch_size": 32}


def test_rerank_changes_order(tmp_path, model):
    store = FakeStore((chunk("a", "pear", 0), 0.9), (chunk("b", "apple apple", 10), 0.8),
                      (chunk("c", "apple", 20), 0.7))
    found = retrieve("apple?", on(tmp_path), store)
    assert [(s.chunk_ids, s.score) for s in found] == [(["b"], 1.0), (["c"], 0.0), (["a"], -1.0)]
    assert model.pairs == [("apple?", "pear"), ("apple?", "apple apple"), ("apple?", "apple")]
    assert model.loads == ["cpu"]


def test_max_sources_applied_after_reranking(tmp_path, model):
    store = FakeStore((chunk("a", "pear", 0), 0.9), (chunk("b", "apple apple", 10), 0.8))
    [source] = retrieve("q", on(tmp_path, max_sources=1), store)
    assert source.chunk_ids == ["b"]


def test_rerank_before_parent_collapse(tmp_path, model):
    parent = "long parent " * 500
    store = FakeStore((child("c1", 100, parent=parent, text="pear"), 0.9),
                      (child("c2", 140, parent=parent, text="apple apple"), 0.8))
    [source] = retrieve("q", on(tmp_path), store)
    assert [text for _, text in model.pairs] == ["pear", "apple apple"]
    assert (source.text, source.score, source.chunk_ids) == (parent, 1.0, ["c1", "c2"])


def test_rerank_off_loads_no_model(tmp_path, model):
    store = FakeStore((chunk("a", "pear"), 0.9))
    searcher = Searcher(config(tmp_path), store)
    candidates = searcher.search("q")
    assert candidates == [store.results[0]]
    assert searcher.rerank("q", candidates) == candidates
    assert searcher.sources(candidates)[0].score == 0.9
    assert model.loads == []


def test_empty_candidates(tmp_path, model):
    assert retrieve("q", on(tmp_path), FakeStore()) == []
    assert Reranker(RerankConfig()).rerank("q", []) == []
    assert model.calls == 0 and model.loads == []


def test_model_loaded_once_per_searcher(tmp_path, model):
    searcher = Searcher(on(tmp_path), FakeStore((chunk("a", "apple"), 0.9)))
    assert model.loads == []
    for question in ("one", "two", "three"):
        searcher.rerank(question, searcher.search(question))
    assert model.loads == ["cpu"] and model.calls == 3


def test_ties_ordered_by_chunk_id_and_input_unchanged(model):
    docs = [chunk("b", "apple"), chunk("a", "apple")]
    found = Reranker(RerankConfig()).rerank("q", docs)
    assert [d.metadata["chunk_id"] for d, _ in found] == ["a", "b"]
    assert [d.metadata["chunk_id"] for d in docs] == ["b", "a"]
    assert all(type(score) is float for _, score in found)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_score_that_is_not_finite_is_an_error(model, bad):
    model.score = lambda text: bad
    with pytest.raises(ValueError, match="not a finite number"):
        Reranker(RerankConfig()).rerank("q", [chunk("a")])


def test_long_chunk_warns(model, caplog):
    reranker = Reranker(RerankConfig())
    long = chunk("a", "apple " * 50)
    with caplog.at_level(logging.WARNING, "ragpipe.query.rerank"):
        reranker.rerank("q", [chunk("s", "short")])
        assert caplog.records == []
        found = reranker.rerank("q", [long, chunk("b", "pear " * 40)])
        reranker.rerank("another question", [long])
    assert len(found) == 2
    [record] = caplog.records
    assert "cut off" in record.getMessage() and "12" in record.getMessage()


class OutOfMemory(Exception):
    pass


@pytest.fixture
def gpu(monkeypatch):
    """A GPU that runs out of memory: at loading, or at the first prediction."""
    monkeypatch.setattr(rerank, "_resolve_device", lambda setting: "cuda")
    monkeypatch.setattr(rerank, "_is_cuda_oom", lambda exc: isinstance(exc, OutOfMemory))
    monkeypatch.setattr(rerank, "_release_gpu_memory", lambda: None)


@pytest.mark.parametrize("fails_at", ["load", "predict"])
def test_out_of_gpu_memory_falls_back_to_cpu(gpu, monkeypatch, caplog, fails_at):
    loads = []

    def out_of_memory(text):
        raise OutOfMemory

    def load(cfg, device):
        loads.append(device)
        if device == "cuda" and fails_at == "load":
            raise OutOfMemory
        return FakeModel(out_of_memory if device == "cuda" else None)

    monkeypatch.setattr(rerank, "_load_model", load)
    reranker = Reranker(RerankConfig(device="auto"))
    with caplog.at_level(logging.WARNING, "ragpipe.query.rerank"):
        for _ in range(2):
            assert reranker.rerank("q", [chunk("a", "apple")])[0][1] == 0.0
    assert loads == ["cuda", "cpu"] and len(caplog.records) == 1
    assert "CPU" in caplog.records[0].getMessage()


def test_cpu_setting_imports_no_torch():
    assert rerank._resolve_device("cpu") == "cpu"


def test_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ValueError, match=r"pip install -e '\.\[index\]'"):
        Reranker(RerankConfig()).rerank("q", [chunk("a")])


def test_agent_loads_no_model(tmp_path, monkeypatch, corpus):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    loaded = forbid_models(monkeypatch)
    out = agent_graph.invoke({"messages": [("user", (
        f"ingestion: {{paths: ['{corpus}']}}\noutput_dir: '{tmp_path / 'data' / 'run'}'\n"
        f"{INDEX_BLOCKS_FOR_AGENT}"))]})
    assert '"status": "ok"' in out["messages"][-1].content, out["messages"][-1].content
    assert loaded == []


@pytest.fixture
def tiny_model(tmp_path):
    """A real CrossEncoder with random weights, small enough to make here."""
    pytest.importorskip("sentence_transformers")
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    folder = tmp_path / "tiny"
    folder.mkdir()
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "apple", "pear", "q"]
    (folder / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    BertTokenizerFast(str(folder / "vocab.txt"), model_max_length=16).save_pretrained(folder)
    BertForSequenceClassification(BertConfig(
        vocab_size=len(words), hidden_size=8, num_hidden_layers=1, num_attention_heads=1,
        intermediate_size=8, max_position_embeddings=16, num_labels=1)).save_pretrained(folder)
    return str(folder)


def test_real_cross_encoder_code_path(tiny_model, caplog):
    reranker = Reranker(RerankConfig(model=tiny_model, batch_size=1))
    with caplog.at_level(logging.WARNING, "ragpipe.query.rerank"):
        found = reranker.rerank("q", [chunk("a", "apple"), chunk("b", "pear " * 100)])
    assert len(found) == 2 and all(math.isfinite(score) for _, score in found)
    assert ["cut off" in r.getMessage() for r in caplog.records] == [True]


def test_model_that_cannot_be_loaded(tmp_path):
    pytest.importorskip("sentence_transformers")
    with pytest.raises(ValueError, match="reranker model"):
        Reranker(RerankConfig(model=str(tmp_path))).rerank("q", [chunk("a")])


@pytest.mark.network
def test_real_reranker():
    pytest.importorskip("sentence_transformers")
    docs = [Document(page_content="Bananas are picked green.", metadata={"chunk_id": "no"}),
            Document(page_content="The app collects your e-mail address and location.",
                     metadata={"chunk_id": "yes"})]
    found = Reranker(RerankConfig()).rerank("What personal data does the app collect?", docs)
    assert found[0][0].metadata["chunk_id"] == "yes" and found[0][1] > found[1][1]
