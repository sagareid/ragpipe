"""BM25 keyword search over chunks.jsonl, and fusing it with dense search."""

import logging
import sys

import pytest
from langchain_core.documents import Document
from test_retrieve import FakeStore, config, tree

from ragpipe.indexing.prepare import IndexingError
from ragpipe.io import write_jsonl
from ragpipe.query.keyword import KeywordIndex, fuse, tokenize
from ragpipe.query.retrieve import Searcher, retrieve


def doc(chunk_id, text, start=0, strategy="recursive", **metadata):
    return Document(page_content=text, metadata={
        "chunk_id": chunk_id, "source": "a.txt", "title": "a", "start_index": start,
        "strategy": strategy, **metadata})


DOCS = [
    doc("plain", "The app collects data about your device.", 0),
    doc("named", "CopAcc keeps the data you enter, under licence 2.0.", 100),
    doc("other", "Payment terms are described in the contract.", 200),
    doc("more", "Notices are sent by post.", 300),
]


def write(tmp_path, docs=DOCS):
    write_jsonl(tmp_path / "data" / "chunks.jsonl", docs)
    return tmp_path / "data"


def built(tmp_path, docs=DOCS, strategy="recursive"):
    pytest.importorskip("rank_bm25")
    return KeywordIndex.from_dir(write(tmp_path, docs), strategy)


def ids(found):
    return [d.metadata["chunk_id"] for d, _ in found]


def hybrid(tmp_path, **extra):
    return config(tmp_path, retrieval={"mode": "hybrid", **extra})


def test_tokens_keep_names_and_numbers():
    assert tokenize("CopAcc's licence, version 2.0 (v3.1).") == [
        "copacc", "s", "licence", "version", "2.0", "v3.1"]
    assert tokenize(" ?!... ") == []


def test_exact_name_found(tmp_path):
    index = built(tmp_path)
    assert ids(index.search("What does CopAcc keep?", 3, {}))[0] == "named"
    assert ids(index.search("copacc", 3, {})) == ["named"]
    assert ids(index.search("2.0", 3, {})) == ["named"]


@pytest.mark.parametrize("docs", [
    [doc("a", "shared apple"), doc("b", "shared pear")],  # idf of "shared" is below zero
    [doc("a", "shared"), doc("b", "shared")],
    [doc("a", "shared apple")],
])
def test_common_words_still_match(tmp_path, docs):
    found = built(tmp_path, docs).search("shared", 5, {})
    assert sorted(ids(found)) == [d.metadata["chunk_id"] for d in docs]
    assert all(type(score) is float for _, score in found)


def test_ties_are_ordered_by_chunk_id(tmp_path):
    docs = [doc(name, "same words", n) for n, name in enumerate("cab")]
    assert ids(built(tmp_path, docs).search("same", 2, {})) == ["a", "b"]


def test_keyword_filter(tmp_path):
    index = built(tmp_path, [
        doc("web", "apple apple apple", source_type="web", lang="en"),
        doc("txt", "apple pear plum", source_type="txt", lang="en"),
        doc("de", "apple", source_type="txt", lang="de"),
        doc("none", "kiwi")])
    assert ids(index.search("apple", 1, {"source_type": "txt", "lang": "en"})) == ["txt"]
    assert index.search("apple", 5, {"source_type": "pdf"}) == []


@pytest.mark.parametrize("provider,expected", [("pinecone", ["listed"]), ("chroma", [])])
def test_filter_on_a_list_follows_the_vector_store(tmp_path, provider, expected):
    pytest.importorskip("rank_bm25")
    write(tmp_path, [doc("listed", "apple", tags=["x", "y"])])
    cfg = config(tmp_path, provider, retrieval={"mode": "hybrid", "filter": {"tags": "x"}})
    assert ids(Searcher(cfg, FakeStore()).search("apple")) == expected


def test_no_matching_words(tmp_path):
    index = built(tmp_path)
    assert index.search("zebra", 5, {}) == []
    assert index.search("?!", 5, {}) == []
    store = FakeStore((DOCS[2], 0.9), (DOCS[0], 0.8), (DOCS[3], 0.7))
    dense = retrieve("zebra", config(tmp_path), store)
    fused = retrieve("zebra", hybrid(tmp_path), store)
    assert [(s.text, s.chunk_ids) for s in fused] == [(s.text, s.chunk_ids) for s in dense]


@pytest.mark.parametrize("docs", [[], [doc("dots", "... !!!")]])
def test_nothing_to_search(tmp_path, docs):
    assert built(tmp_path, docs).search("apple", 5, {}) == []


def test_fuse_scores():
    a, b, c = doc("a", "a"), doc("b", "b"), doc("c", "c")
    first, second = [a, b, c], [c, b, a]
    found = fuse([first, second], 10)
    scores = {d.metadata["chunk_id"]: score for d, score in found}
    assert scores["a"] == 1 / 61 + 1 / 63 and len(found) == 3
    assert ids(found) == ["a", "c", "b"]  # a and c tie, ordered by chunk_id
    assert first == [a, b, c] and second == [c, b, a]


def test_fuse_counts_a_repeated_chunk_once_at_its_best_rank():
    a, again, b = doc("a", "a"), doc("a", "a"), doc("b", "b")
    found = fuse([[a, again, b]], 10, c=10)
    assert [(d.metadata["chunk_id"], score) for d, score in found] == [("a", 1 / 11), ("b", 1 / 13)]
    assert fuse([[a, b]], 1) == [(a, 1 / 61)]
    assert fuse([[], []], 5) == []


def test_hybrid_takes_k_from_each_search(tmp_path):
    built(tmp_path)
    store = FakeStore((DOCS[2], 0.9), (DOCS[3], 0.8), (DOCS[0], 0.7))
    candidates = Searcher(hybrid(tmp_path, k=2), store).search("CopAcc data")
    assert store.calls == [("CopAcc data", 2, {})]
    assert len(candidates) == 2 and set(ids(candidates)) == {"other", "named"}


def test_keyword_index_built_once_and_only_for_hybrid(tmp_path, monkeypatch):
    pytest.importorskip("rank_bm25")
    out, loads = write(tmp_path), []
    real = KeywordIndex.from_dir
    monkeypatch.setattr(KeywordIndex, "from_dir",
                        lambda *args: loads.append(args) or real(*args))
    Searcher(config(tmp_path), FakeStore()).search("data")
    assert loads == []
    searcher = Searcher(hybrid(tmp_path), FakeStore())
    assert loads == []
    searcher.search("data")
    searcher.search("CopAcc")
    assert loads == [(out, "recursive", False)]


def test_hybrid_writes_nothing(tmp_path):
    built(tmp_path)
    before = tree(tmp_path)
    retrieve("data", hybrid(tmp_path), FakeStore())
    assert tree(tmp_path) == before


def test_parents_come_from_the_prepared_chunks(tmp_path):
    pytest.importorskip("rank_bm25")
    out = write(tmp_path, [doc("k", "CopAcc", 45, "small_to_big", parent_id="p")])
    write_jsonl(out / "parents.jsonl", [doc("p", "the CopAcc parent", 40, "small_to_big")])
    cfg = config(tmp_path, strategy="small_to_big", retrieval={"mode": "hybrid"})
    [source] = retrieve("copacc", cfg, FakeStore())
    assert (source.text, source.start_index, source.chunk_ids) == ("the CopAcc parent", 40, ["k"])


def test_missing_chunks_file(tmp_path):
    pytest.importorskip("rank_bm25")
    store = FakeStore((DOCS[0], 0.9))
    with pytest.raises(FileNotFoundError, match="run `ragpipe chunk` first"):
        retrieve("data", hybrid(tmp_path), store)
    assert retrieve("data", config(tmp_path), store)[0].chunk_ids == ["plain"]
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize("strategies", [["recursive"], ["small_to_big", "recursive"]])
def test_other_strategy_rejected(tmp_path, strategies):
    pytest.importorskip("rank_bm25")
    write(tmp_path, [doc(str(n), "apple", n, s) for n, s in enumerate(strategies)])
    cfg = config(tmp_path, strategy="small_to_big", retrieval={"mode": "hybrid"})
    with pytest.raises(IndexingError, match="recursive.*small_to_big"):
        retrieve("apple", cfg, FakeStore())


def test_missing_package_only_matters_for_hybrid(tmp_path, monkeypatch, caplog):
    write(tmp_path)
    monkeypatch.setitem(sys.modules, "rank_bm25", None)  # as if not installed
    assert retrieve("data", config(tmp_path), FakeStore()) == []
    with pytest.raises(ValueError, match=r"pip install -e '\.\[index\]'"):
        retrieve("data", hybrid(tmp_path), FakeStore())


def test_a_word_only_in_the_title_is_found(tmp_path):
    pytest.importorskip("rank_bm25")
    parent = doc("p", "Either party may end it.", strategy="small_to_big", level="parent")
    kid = doc("k", "Either party may end it.", strategy="small_to_big", parent_id="p",
              title="Kenway_NDA")
    out = write(tmp_path, [kid])
    write_jsonl(out / "parents.jsonl", [parent])
    assert KeywordIndex.from_dir(out, "small_to_big").search("Kenway", 3, {}) == []
    [(found, _)] = KeywordIndex.from_dir(out, "small_to_big", True).search("Kenway", 3, {})
    assert found.page_content == "Kenway NDA\n\nEither party may end it."
    assert found.metadata["parent_text"] == "Either party may end it."

    cfg = config(tmp_path, strategy="small_to_big", retrieval={"mode": "hybrid"})
    cfg.chunking.title_in_chunks = True
    assert [d.metadata["chunk_id"] for d, _ in Searcher(cfg, FakeStore()).search("Kenway")] == ["k"]
