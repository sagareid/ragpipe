from langchain_core.documents import Document
from ragpipe.io import write_jsonl, read_jsonl, make_id, content_hash
from ragpipe.documents import clean_text, finalize_documents


def test_jsonl_roundtrip(tmp_path):
    p = tmp_path / "out" / "d.jsonl"
    n = write_jsonl(p, [Document(page_content="café", metadata={"page": 1, "source": "a"})])
    assert n == 1 and not p.with_suffix(".tmp").exists()
    [d] = read_jsonl(p)
    assert d.page_content == "café" and d.metadata == {"page": 1, "source": "a"}


def test_make_id_stable_and_distinct():
    assert make_id("a", "b") == make_id("a", "b") != make_id("ab", "")
    assert len(make_id("x")) == 32


def test_clean_text():
    assert clean_text("  a\r\n\r\n\r\n\r\nb  \t c \n") == "a\n\nb c"


def test_finalize_sets_contract_and_drops_empty():
    docs = [Document(page_content="Hello  world", metadata={"source": "/x/notes.md"}),
            Document(page_content=" \n\t ", metadata={"source": "/x/empty.md"})]
    [d] = finalize_documents(docs, "md")
    assert d.page_content == "Hello world"
    assert d.metadata["source_type"] == "md" and d.metadata["title"] == "notes"
    assert d.metadata["content_hash"] == content_hash("Hello world")
    assert d.metadata["doc_id"] == finalize_documents(docs, "md")[0].metadata["doc_id"]
    assert "doc_id" not in docs[0].metadata  # input not mutated


def test_finalize_dedupes_by_content():
    docs = [Document(page_content="same", metadata={"source": "https://a/x"}),
            Document(page_content="same", metadata={"source": "https://a/x?ref=1"})]
    out = finalize_documents(docs, "web")
    assert [d.metadata["source"] for d in out] == ["https://a/x"]
