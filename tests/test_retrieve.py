import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings

from ragpipe.agent.graph import graph as agent_graph
from ragpipe.config import Config
from ragpipe.embedding.embedders import EMBEDDERS
from ragpipe.indexing import stores
from ragpipe.indexing.prepare import IndexingError, prepare_chunks
from ragpipe.io import write_jsonl
from ragpipe.query.retrieve import Searcher, Source, open_store, retrieve

MODEL = "test/fake"
KEY = "pcsk-fake-pinecone-0008"


def config(tmp_path, provider="chroma", model=MODEL, strategy="recursive", **extra):
    return Config.model_validate({
        "output_dir": str(tmp_path / "data"),
        "chunking": {"strategy": strategy},
        "embedding": {"provider": "huggingface", "model": model},
        "vector_store": {"provider": provider},
        **extra,
    })


def chunk(chunk_id, text="chunk text", start=0, source="a.txt", **metadata):
    return Document(page_content=text, metadata={
        "chunk_id": chunk_id, "source": source, "title": source.split(".")[0],
        "start_index": start, **metadata})


def child(chunk_id, start, parent_start=100, parent="the whole parent passage", **kwargs):
    return chunk(chunk_id, start=start, parent_id=f"p{parent_start}", parent_text=parent,
                 parent_start_index=parent_start, **kwargs)


class FakeStore:
    """Returns fixed (chunk, similarity) pairs and records how it was asked."""

    def __init__(self, *results):
        self.results, self.calls = list(results), []

    def similarity_search_with_score(self, query, k=4, **kwargs):
        self.calls.append((query, k, kwargs))
        return self.results[:k]


class Words(Embeddings):
    """One axis per word. A query is prompted differently from a document, as with Qwen."""

    AXES = ("apple", "banana", "cherry")

    def __init__(self):
        self.queries = []

    def _vector(self, text):
        return [float(text.count(word)) for word in self.AXES] + [0.01]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        return self._vector(text)


INDEX_BLOCKS_FOR_AGENT = (
    "embedding: {provider: huggingface, model: test/fake}\n"
    "vector_store: {provider: pinecone}\n"
    "retrieval: {mode: hybrid, rerank: {}}\n")


def forbid_models(monkeypatch):
    """Records any attempt to load the embedder, the reranker or the keyword index."""
    from ragpipe.query import rerank
    from ragpipe.query.keyword import KeywordIndex

    loaded = []
    monkeypatch.setitem(EMBEDDERS, "huggingface", loaded.append)
    monkeypatch.setattr(rerank, "_load_model", lambda *args: loaded.append(args))
    monkeypatch.setattr(KeywordIndex, "from_dir", lambda *args: loaded.append(args))
    return loaded


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    for name in ("PINECONE_API_KEY", "GOOGLE_API_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def embedder(monkeypatch):
    """A fake model, with a count of how often one was built."""
    built = SimpleNamespace(count=0, model=Words())

    def build(cfg):
        built.count += 1
        return built.model

    monkeypatch.setitem(EMBEDDERS, "huggingface", build)
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [], "chroma": []})
    return built


@pytest.fixture
def chroma():
    pytest.importorskip("langchain_chroma")
    from chromadb.api.client import SharedSystemClient

    SharedSystemClient.clear_system_cache()
    yield
    SharedSystemClient.clear_system_cache()


def index_chroma(cfg, docs, embeddings, namespace="recursive", prefix=""):
    handle = stores.VECTOR_STORES["chroma"](cfg, embeddings, namespace)
    if docs:
        handle.store.add_documents(docs, ids=[prefix + d.metadata["chunk_id"] for d in docs])
    return handle


def tree(folder):
    return sorted(str(p.relative_to(folder)) for p in Path(folder).rglob("*"))


# Collapsing


def test_children_collapse_to_parent(tmp_path):
    store = FakeStore((child("c2", 140), 0.5), (child("c3", 180), 0.9), (child("c1", 100), 0.7))
    [source] = retrieve("q", config(tmp_path), store)
    assert source == Source(text="the whole parent passage", source="a.txt", title="a",
                            start_index=100, score=0.9, chunk_ids=["c1", "c2", "c3"])


def test_recursive_chunks_returned_as_is(tmp_path):
    store = FakeStore((chunk("r1", "first", 0), 0.9), (chunk("r2", "second", 50), 0.8))
    found = retrieve("q", config(tmp_path), store)
    assert [(s.text, s.start_index, s.chunk_ids) for s in found] == [
        ("first", 0, ["r1"]), ("second", 50, ["r2"])]


def test_max_sources_and_order(tmp_path):
    # Two children of the best parent must not use up two of the places.
    store = FakeStore((child("low", 0, 0, "A"), 0.1), (child("top", 300, 300, "C"), 0.9),
                      (child("top2", 310, 300, "C"), 0.8), (child("mid", 200, 200, "B"), 0.5))
    cfg = config(tmp_path, retrieval={"k": 10, "max_sources": 2})
    found = retrieve("q", cfg, store)
    assert [(s.text, s.score) for s in found] == [("C", 0.9), ("B", 0.5)]
    assert store.calls == [("q", 10, {})]


def test_same_position_in_other_sources_stays_apart(tmp_path):
    store = FakeStore((child("x", 100), 0.9), (child("y", 100, source="b.txt"), 0.8))
    assert [s.source for s in retrieve("q", config(tmp_path), store)] == ["a.txt", "b.txt"]


def test_identical_passage_from_two_folders_appears_once(tmp_path):
    store = FakeStore((child("c1", 100), 0.9), (child("c1", 100), 0.9),
                      (chunk("r1", "same", 7), 0.5), (chunk("r1", "same", 7), 0.5))
    found = retrieve("q", config(tmp_path), store)
    assert [s.chunk_ids for s in found] == [["c1"], ["r1"]]


def test_positions_are_ints(tmp_path):
    """Pinecone returns every number as a float."""
    store = FakeStore((child("c", 120.0, 100.0), 0.9), (chunk("r", start=7.0), 0.5))
    found = retrieve("q", config(tmp_path), store)
    assert [(s.start_index, type(s.start_index)) for s in found] == [(100, int), (7, int)]


def test_no_results(tmp_path):
    assert retrieve("q", config(tmp_path), FakeStore()) == []


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_rejected(tmp_path, question):
    store = FakeStore()
    with pytest.raises(ValueError, match="question"):
        retrieve(question, config(tmp_path), store)
    assert store.calls == []


# Filters


@pytest.mark.parametrize("wanted", [{"source_type": "txt"}, {"source_type": "txt", "title": "a"}])
def test_filter_passed_to_store(tmp_path, wanted):
    store = FakeStore()
    retrieve("q", config(tmp_path, "pinecone", retrieval={"filter": wanted, "k": 3}), store)
    assert store.calls == [("q", 3, {"filter": wanted})]


@pytest.mark.parametrize("wanted,expected", [
    ({"source_type": "txt"}, ["one", "two"]),
    ({"source_type": "txt", "title": "b"}, ["two"]),
    ({"source_type": "web", "title": "a"}, []),
])
def test_filter_on_real_chroma(chroma, embedder, tmp_path, wanted, expected):
    cfg = config(tmp_path, retrieval={"filter": wanted})
    index_chroma(cfg, [chunk("one", "apple", source="a.txt", source_type="txt"),
                       chunk("two", "apple banana", source="b.txt", source_type="txt"),
                       chunk("three", "apple", source="c.html", source_type="web")],
                 embedder.model)
    found = retrieve("apple", cfg, open_store(cfg))
    assert [i for s in found for i in s.chunk_ids] == expected


def test_chroma_scores_are_similarities(chroma, embedder, tmp_path):
    cfg = config(tmp_path)
    index_chroma(cfg, [chunk("far", "cherry", 0), chunk("near", "apple", 10),
                       chunk("middle", "apple banana", 20)], embedder.model)
    embedder.model.queries.clear()
    found = retrieve("apple", cfg, open_store(cfg))
    assert [s.chunk_ids[0] for s in found] == ["near", "middle", "far"]
    assert found[0].score == pytest.approx(1.0, abs=1e-3)
    assert found[1].score == pytest.approx(0.7071, abs=1e-2)
    assert found[0].score > found[1].score > found[2].score
    assert embedder.model.queries[-1] == "apple"  # the query side of the model


def test_prepared_parents_come_back_from_chroma(chroma, embedder, tmp_path):
    """What indexing stores is what retrieval reads."""
    cfg = config(tmp_path, strategy="small_to_big")
    parent = chunk("p", "apple parent", 40)
    docs = prepare_chunks([chunk("k", "apple", 45, parent_id="p")], [parent])
    index_chroma(cfg, docs, embedder.model, namespace="small_to_big")
    [source] = retrieve("apple", cfg, open_store(cfg))
    assert (source.text, source.start_index, source.chunk_ids) == ("apple parent", 40, ["k"])


# Opening read-only


def test_open_store_uses_the_fixed_namespace(chroma, embedder, tmp_path):
    cfg = config(tmp_path)
    cfg.vector_store.namespace_from_strategy, cfg.vector_store.namespace = False, "mine"
    index_chroma(cfg, [chunk("c", "apple")], embedder.model, namespace="mine")
    assert open_store(cfg)._collection.name == "ragpipe-mine"


@pytest.mark.parametrize("state", ["no folder", "empty folder", "no database", "no namespace"])
def test_missing_index_not_created(embedder, tmp_path, request, state):
    cfg = config(tmp_path)
    folder = tmp_path / "data" / "chroma"
    if state == "empty folder":
        folder.mkdir(parents=True)
    elif state == "no database":
        stores._chroma_state(folder, "ragpipe", MODEL, 4)
    elif state == "no namespace":
        request.getfixturevalue("chroma")
        index_chroma(cfg, [chunk("c")], embedder.model, namespace="small_to_big")
    before = tree(tmp_path)
    with pytest.raises(IndexingError, match="run `ragpipe index` first"):
        open_store(cfg)
    assert tree(tmp_path) == before
    if state != "no namespace":
        assert embedder.count == 0  # found out before the model was loaded
    else:
        import chromadb

        client = chromadb.PersistentClient(path=str(folder), settings=stores._chroma_settings())
        assert [c.name for c in client.list_collections()] == ["ragpipe-small_to_big"]


def test_other_model_refused(chroma, embedder, tmp_path):
    index_chroma(config(tmp_path), [chunk("c")], embedder.model)
    with pytest.raises(IndexingError, match="test/fake.*other/model.*vector_store.index"):
        open_store(config(tmp_path, model="other/model"))
    assert embedder.count == 0


def test_other_dimension_refused(chroma, embedder, tmp_path):
    index_chroma(config(tmp_path), [chunk("c")], DeterministicFakeEmbedding(size=8))
    with pytest.raises(IndexingError, match="of size 4.*vector_store.index"):
        open_store(config(tmp_path))


def test_foreign_collection_refused(chroma, embedder, tmp_path):
    import chromadb

    cfg = config(tmp_path)
    index_chroma(cfg, [chunk("c")], embedder.model, namespace="small_to_big")
    client = chromadb.PersistentClient(path=str(tmp_path / "data" / "chroma"),
                                       settings=stores._chroma_settings())
    client.create_collection("ragpipe-recursive", embedding_function=None)
    with pytest.raises(IndexingError, match="not created by ragpipe"):
        open_store(cfg)


def test_open_store_without_index_blocks(tmp_path):
    with pytest.raises(ValueError, match="vector_store"):
        open_store(Config(output_dir=tmp_path))


class FakePinecone:
    """A client with no way to create anything: a write would raise AttributeError."""

    def __init__(self, index=None, tags=None, dimension=4, namespaces=(), matches=()):
        self.tags = tags if tags is not None else {"embedding_model": "test_fake",
                                                   "generation": "g"}
        self.index, self.dimension = index, dimension
        self.namespaces, self.matches, self.queries = namespaces, matches, []

    def has_index(self, name):
        return self.index is not None

    def describe_index(self, name):
        return SimpleNamespace(dimension=self.dimension, metric="cosine", tags=self.tags,
                               status=SimpleNamespace(ready=True, state="Ready"))

    def Index(self, name):
        return self.index


@pytest.fixture
def pinecone_client(monkeypatch):
    pytest.importorskip("langchain_pinecone")
    import pinecone

    real = pinecone.Pinecone(api_key=KEY).Index(host="https://ragpipe-x.pinecone.io")
    monkeypatch.setenv("PINECONE_API_KEY", KEY)

    def install(exists=True, **kwargs):
        fake = FakePinecone(real if exists else None, **kwargs)
        monkeypatch.setattr(real, "describe_index_stats",
                            lambda: SimpleNamespace(namespaces=dict.fromkeys(fake.namespaces)))

        def query(**asked):
            fake.queries.append(asked)
            return {"matches": [dict(m, metadata=dict(m["metadata"])) for m in fake.matches]}

        monkeypatch.setattr(real, "query", query)
        monkeypatch.setattr(pinecone, "Pinecone", lambda api_key: fake)
        return fake

    return install


@pytest.mark.parametrize("found,match", [
    (dict(exists=False), "run `ragpipe index` first"),
    (dict(namespaces=["small_to_big"]), "run `ragpipe index` first"),
    (dict(namespaces=["recursive"], tags={}), "not created by ragpipe"),
    (dict(namespaces=["recursive"], tags={"embedding_model": "x", "generation": "g"}),
     "vector_store.index"),
    (dict(namespaces=["recursive"], dimension=8), "of size 4"),
])
def test_pinecone_refused_without_writing(pinecone_client, embedder, tmp_path, found, match):
    pinecone_client(**found)
    with pytest.raises(IndexingError, match=match):
        open_store(config(tmp_path, "pinecone"))
    assert not (tmp_path / "data").exists()


def test_pinecone_search(pinecone_client, embedder, tmp_path):
    match = {"id": "1", "score": 0.83, "metadata": {
        "text": "child", "chunk_id": "c", "source": "a.txt", "title": "a", "start_index": 12.0,
        "parent_id": "p", "parent_text": "parent", "parent_start_index": 10.0}}
    fake = pinecone_client(namespaces=["recursive"], matches=[match])
    wanted = {"source_type": "txt", "title": "a"}
    cfg = config(tmp_path, "pinecone", retrieval={"filter": wanted, "k": 7})
    [source] = retrieve("apple", cfg, open_store(cfg))
    assert source == Source("parent", "a.txt", "a", 10, 0.83, ["c"])
    assert type(source.start_index) is int
    [asked] = fake.queries
    assert (asked["filter"], asked["top_k"], asked["namespace"]) == (wanted, 7, "recursive")
    assert embedder.model.queries[-1] == "apple"


# Agent callers and imports


def test_agent_with_retrieval_block_runs_phase_one_only(monkeypatch, tmp_path, corpus):
    monkeypatch.setitem(EMBEDDERS, "huggingface", lambda cfg: pytest.fail("loaded an embedder"))
    monkeypatch.setattr(stores, "open_store", lambda cfg: pytest.fail("searched"))
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    payload = {"ingestion": {"paths": [str(corpus)]}, "output_dir": str(tmp_path / "data" / "run"),
               "embedding": {"provider": "huggingface", "model": MODEL},
               "vector_store": {"provider": "chroma"}, "retrieval": {"k": 3}}
    out = agent_graph.invoke({"messages": [{"role": "user", "content": json.dumps(payload)}]})
    reply = json.loads(out["messages"][-1].content)
    assert reply["status"] == "ok" and "chunks" in reply["counts"], reply
    assert not (tmp_path / "data" / "run" / "chroma").exists()


def test_imports_stay_light(tmp_path):
    script = (
        "import sys, ragpipe.cli, ragpipe.query.retrieve\n"
        "bad = [n for n in sys.modules if n.split('.')[0] in\n"
        "       ('pinecone', 'chromadb', 'torch', 'langchain_pinecone', 'langchain_chroma',\n"
        "        'sentence_transformers', 'langchain_huggingface')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path)


# The index must match chunking.title_in_chunks


WITHOUT = ("This index was built without titles, but `chunking.title_in_chunks` is on. Run "
           "`ragpipe index` with the same config and options, then search again.")
WITH = ("This index was built with titles, but `chunking.title_in_chunks` is off. Run "
        "`ragpipe index` with the same config and options, then search again.")


def titled(tmp_path, on=True, **extra):
    cfg = config(tmp_path, strategy="small_to_big", **extra)
    cfg.chunking.title_in_chunks = on
    return cfg


@pytest.mark.parametrize("on,marked,message", [
    (True, [False, False], WITHOUT),  # an old index
    (True, [True, False], WITHOUT),  # partly updated
    (False, [True, True], WITH),
    (False, [False, True], WITH),
])
def test_search_stops_when_the_index_and_setting_differ(tmp_path, on, marked, message):
    store = FakeStore(*[(child(f"c{n}", n, **({"title_in_chunks": True} if mark else {})), 0.9)
                        for n, mark in enumerate(marked)])
    with pytest.raises(IndexingError) as refused:
        retrieve("q", titled(tmp_path, on), store)
    assert str(refused.value) == message


@pytest.mark.parametrize("on", [True, False])
def test_matching_index_is_searched(tmp_path, on):
    mark = {"title_in_chunks": True} if on else {}
    store = FakeStore((child("c", 100, **mark), 0.9))
    assert [s.chunk_ids for s in retrieve("q", titled(tmp_path, on), store)] == [["c"]]


@pytest.mark.parametrize("on", [True, False])
def test_no_results_is_not_a_mismatch(tmp_path, on):
    assert retrieve("q", titled(tmp_path, on), FakeStore()) == []


def test_only_the_stores_chunks_are_checked(tmp_path):
    """Keyword results are prepared from the files, so they always match the setting and
    would hide an old vector if they were merged first."""
    pytest.importorskip("rank_bm25")
    old = child("c", 100, strategy="small_to_big")
    write_jsonl(tmp_path / "data" / "chunks.jsonl", [chunk("c", "chunk text", 100, parent_id="p",
                                                           strategy="small_to_big")])
    write_jsonl(tmp_path / "data" / "parents.jsonl",
                [chunk("p", "parent", strategy="small_to_big")])
    with pytest.raises(IndexingError, match="without titles"):
        Searcher(titled(tmp_path, retrieval={"mode": "hybrid"}), FakeStore((old, 0.9))).search(
            "chunk")


@pytest.mark.parametrize("on,message", [(True, "without titles"), (False, "with titles")])
def test_mismatch_on_real_chroma(chroma, embedder, tmp_path, on, message):
    """What indexing stores is what the check reads."""
    parent = chunk("p", "apple parent")
    docs = prepare_chunks([chunk("k", "apple", parent_id="p")], [parent], not on)
    index_chroma(titled(tmp_path), docs, embedder.model, namespace="small_to_big")
    cfg = titled(tmp_path, on)
    with pytest.raises(IndexingError, match=message):
        retrieve("apple", cfg, open_store(cfg))
    cfg = titled(tmp_path, not on)
    assert [s.text for s in retrieve("apple", cfg, open_store(cfg))] == ["apple parent"]
