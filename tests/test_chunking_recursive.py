import pytest
from langchain_core.documents import Document
from ragpipe.config import ChunkingConfig
from ragpipe.chunking.strategies import CHUNKERS
from ragpipe.chunking.pipeline import run_chunking
from ragpipe.chunking.splitters import length_function
from ragpipe.io import write_jsonl, read_jsonl

TEXT = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
DOC = Document(page_content=TEXT, metadata={"doc_id": "d1", "source": "s.md", "title": "s"})
CFG = ChunkingConfig(strategy="recursive", params={"chunk_size": 200, "chunk_overlap": 20})


def test_registry_has_recursive():
    assert "recursive" in CHUNKERS


def test_sizes_and_offsets():
    out = CHUNKERS["recursive"]([DOC], CFG)
    assert len(out.chunks) > 1 and out.parents == []
    for c in out.chunks:
        s = c.metadata["start_index"]
        assert len(c.page_content) <= 200
        assert TEXT[s:s + len(c.page_content)] == c.page_content


def test_metadata_and_ids():
    out = CHUNKERS["recursive"]([DOC], CFG)
    assert [c.metadata["chunk_index"] for c in out.chunks] == list(range(len(out.chunks)))
    assert all(c.metadata["strategy"] == "recursive" and c.metadata["source"] == "s.md" for c in out.chunks)
    ids = [c.metadata["chunk_id"] for c in out.chunks]
    assert len(set(ids)) == len(ids)
    assert ids == [c.metadata["chunk_id"] for c in CHUNKERS["recursive"]([DOC], CFG).chunks]


def test_short_doc_single_chunk():
    out = CHUNKERS["recursive"]([Document(page_content="Hello world.", metadata={"doc_id": "d2", "source": "x"})], CFG)
    assert [c.page_content for c in out.chunks] == ["Hello world."]


def test_no_empty_chunks():
    out = CHUNKERS["recursive"]([Document(page_content="a\n\n\n\n   \n\nb", metadata={"doc_id": "d3", "source": "x"})], CFG)
    assert all(c.page_content.strip() for c in out.chunks)


def test_markdown_separators_accepted():
    cfg = ChunkingConfig(strategy="recursive", params={"chunk_size": 200, "chunk_overlap": 0, "separators": "markdown"})
    assert CHUNKERS["recursive"]([DOC], cfg).chunks


def test_run_chunking_files(tmp_path):
    docs = tmp_path / "documents.jsonl"
    write_jsonl(docs, [DOC])
    (tmp_path / "parents.jsonl").write_text("stale\n")
    res = run_chunking(docs, tmp_path, CFG)
    assert res.parents_path is None and not (tmp_path / "parents.jsonl").exists()
    assert len(read_jsonl(res.chunks_path)) == res.n_chunks > 1


def test_run_chunking_missing_documents(tmp_path):
    with pytest.raises(FileNotFoundError, match="ragpipe ingest"):
        run_chunking(tmp_path / "documents.jsonl", tmp_path, CFG)


@pytest.mark.network
def test_token_length_function():
    cfg = ChunkingConfig(strategy="recursive", length_fn="tokens", params={"chunk_size": 64, "chunk_overlap": 8})
    fn = length_function(cfg)
    assert all(fn(c.page_content) <= 64 for c in CHUNKERS["recursive"]([DOC], cfg).chunks)


WORDS = " ".join(f"w{i}" for i in range(400))
WDOC = Document(page_content=WORDS, metadata={"doc_id": "dw", "source": "w.txt"})


def test_offsets_correct_when_length_is_not_chars(monkeypatch):
    # Overlap counted in words (like tokens) must not break start_index (LangChain treats it as chars).
    from ragpipe.chunking import splitters
    monkeypatch.setattr(splitters, "length_function", lambda chunking: lambda t: len(t.split()))
    cfg = ChunkingConfig(strategy="recursive", params={"chunk_size": 50, "chunk_overlap": 10})
    out = CHUNKERS["recursive"]([WDOC], cfg)
    assert len(out.chunks) > 1
    for c in out.chunks:
        s = c.metadata["start_index"]
        assert s >= 0 and WORDS[s:s + len(c.page_content)] == c.page_content


def test_size_limit_holds_for_non_additive_length(monkeypatch):
    # Real tokenizers are not additive: a joined chunk can count more than its pieces did.
    from ragpipe.chunking import splitters
    fn = lambda t: len(t.split()) + (3 if len(t) > 60 else 0)
    monkeypatch.setattr(splitters, "length_function", lambda chunking: fn)
    cfg = ChunkingConfig(strategy="recursive", params={"chunk_size": 50, "chunk_overlap": 0})
    out = CHUNKERS["recursive"]([WDOC], cfg)
    assert out.chunks and all(fn(c.page_content) <= 50 for c in out.chunks)
    for c in out.chunks:
        s = c.metadata["start_index"]
        assert WORDS[s:s + len(c.page_content)] == c.page_content
