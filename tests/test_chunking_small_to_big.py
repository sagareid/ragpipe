from langchain_core.documents import Document
from ragpipe.config import ChunkingConfig
from ragpipe.chunking.strategies import CHUNKERS
from ragpipe.chunking.pipeline import run_chunking
from ragpipe.chunking.validate import validate_chunks
from ragpipe.io import write_jsonl, read_jsonl

TEXT = "\n\n".join(f"Section {i}. " + "token " * 60 for i in range(8))
DOC = Document(page_content=TEXT, metadata={"doc_id": "d1", "source": "s.md"})
CFG = ChunkingConfig(strategy="small_to_big",
                     params={"parent_chunk_size": 400, "child_chunk_size": 100, "child_overlap": 10})


def test_children_inside_parents():
    out = CHUNKERS["small_to_big"]([DOC], CFG)
    parents = {p.metadata["chunk_id"]: p for p in out.parents}
    assert out.chunks and out.parents
    for c in out.chunks:
        p = parents[c.metadata["parent_id"]]
        s = c.metadata["start_index"]
        assert c.metadata["level"] == "child" and p.metadata["level"] == "parent"
        assert c.page_content in p.page_content
        assert TEXT[s:s + len(c.page_content)] == c.page_content
        assert len(c.page_content) <= 100 and len(p.page_content) <= 400


def test_validate_ok(tmp_path):
    docs = tmp_path / "documents.jsonl"
    write_jsonl(docs, [DOC])
    res = run_chunking(docs, tmp_path, CFG)
    assert res.parents_path is not None and res.n_parents > 0
    assert validate_chunks(docs, res.chunks_path, res.parents_path, CFG) == []


def test_validate_detects_bad_parent_and_offset(tmp_path):
    docs = tmp_path / "documents.jsonl"
    write_jsonl(docs, [DOC])
    res = run_chunking(docs, tmp_path, CFG)
    chunks = read_jsonl(res.chunks_path)
    chunks[0].metadata["parent_id"] = "missing"
    chunks[1].metadata["start_index"] += 1
    write_jsonl(res.chunks_path, chunks)
    errors = validate_chunks(docs, res.chunks_path, res.parents_path, CFG)
    assert any("parent_id" in e for e in errors) and any("start_index" in e for e in errors)


def test_validate_detects_oversize(tmp_path):
    docs = tmp_path / "documents.jsonl"
    write_jsonl(docs, [DOC])
    cfg = ChunkingConfig(strategy="recursive", params={"chunk_size": 200, "chunk_overlap": 0})
    res = run_chunking(docs, tmp_path, cfg)
    small = ChunkingConfig(strategy="recursive", params={"chunk_size": 50, "chunk_overlap": 0})
    assert any("too long" in e for e in validate_chunks(docs, res.chunks_path, None, small))
