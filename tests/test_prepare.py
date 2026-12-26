import copy
import json

import pytest
from langchain_core.documents import Document

from ragpipe.indexing.prepare import IndexingError, prepare_chunks

LIMIT = 40_960


def child(chunk_id="c1", parent_id="p1", **meta):
    return Document(page_content="child text", metadata={
        "chunk_id": chunk_id, "parent_id": parent_id, "level": "child",
        "source": "https://example.com/a", "strategy": "small_to_big",
        "chunk_index": 0, "start_index": 7, **meta})


def parent(chunk_id="p1", **meta):
    return Document(page_content="parent text around the child", metadata={
        "chunk_id": chunk_id, "level": "parent", "start_index": 3, **meta})


def recursive(text="text", **meta):
    return Document(page_content=text, metadata={"chunk_id": "r1", **meta})


def dumped(docs):
    return [(d.page_content, json.dumps(d.metadata)) for d in docs]


def test_fetch_time_does_not_change_output():
    def run(when):
        return prepare_chunks([child(fetched_at=when), recursive(fetched_at=when)],
                              [parent(fetched_at=when)])

    first, second = run("2026-12-24T00:00:00+00:00"), run("2026-12-25T11:30:00+00:00")
    assert dumped(first) == dumped(second)
    assert all("fetched_at" not in d.metadata for d in first)


def test_parent_text_attached():
    [out] = prepare_chunks([child()], [parent()])
    assert out.page_content == "child text"
    assert out.metadata["parent_text"] == "parent text around the child"
    assert out.metadata["parent_start_index"] == 3
    for key, value in child().metadata.items():
        assert out.metadata[key] == value


def test_recursive_chunks_need_no_parents():
    [out] = prepare_chunks([recursive(source="a.txt", start_index=0, strategy="recursive")], [])
    assert out.metadata == {"chunk_id": "r1", "source": "a.txt", "start_index": 0,
                            "strategy": "recursive"}


def test_missing_parent():
    with pytest.raises(IndexingError, match="orphan-chunk"):
        prepare_chunks([child(chunk_id="orphan-chunk", parent_id="gone")], [parent()])
    assert issubclass(IndexingError, ValueError)


def test_metadata_types():
    [out] = prepare_chunks(
        [Document(page_content="t", metadata={"a": None, "b": {"x": 1}, "c": [1, 2], "d": 3})], [])
    assert out.metadata == {"b": '{"x": 1}', "c": ["1", "2"], "d": 3}


def test_booleans_and_scalars_are_kept():
    [out] = prepare_chunks([recursive(yes=True, no=False, score=1.5, title="Café")], [])
    assert out.metadata["yes"] is True and out.metadata["no"] is False
    assert out.metadata["score"] == 1.5 and out.metadata["title"] == "Café"


def test_nested_values_have_stable_key_order():
    one = recursive(d={"b": 1, "a": {"z": 2, "y": 3}}, lst=[{"b": 1, "a": 2}, "s", True])
    two = recursive(d={"a": {"y": 3, "z": 2}, "b": 1}, lst=[{"a": 2, "b": 1}, "s", True])
    first, second = prepare_chunks([one], []), prepare_chunks([two], [])
    assert dumped(first) == dumped(second)
    assert first[0].metadata["d"] == '{"a": {"y": 3, "z": 2}, "b": 1}'
    assert first[0].metadata["lst"] == ['{"a": 2, "b": 1}', "s", "true"]


def test_inputs_not_modified():
    chunks = [child(fetched_at="now", extra={"k": [1]}, tags=[1, None])]
    parents = [parent(fetched_at="now")]
    before = copy.deepcopy((chunks, parents))
    out = prepare_chunks(chunks, parents)
    assert (chunks, parents) == before
    assert out[0] is not chunks[0] and out[0].metadata is not chunks[0].metadata


def _size(doc):
    return len(doc.page_content.encode()) + len(json.dumps(doc.metadata, ensure_ascii=False).encode())


def test_oversized_metadata():
    overhead = _size(recursive(text=""))
    # "é" is one character but two UTF-8 bytes
    half, odd = divmod(LIMIT - overhead, 2)
    exact = recursive(text="é" * half + "x" * odd)
    assert _size(exact) == LIMIT
    assert len(prepare_chunks([exact], [])) == 1

    over = recursive(text=exact.page_content + "x")
    assert len(over.page_content) < LIMIT // 2 + 10
    with pytest.raises(IndexingError, match="r1"):
        prepare_chunks([over], [])


def test_parent_text_counts_towards_the_limit():
    big = parent()
    big.page_content = "x" * LIMIT
    with pytest.raises(IndexingError, match="c1"):
        prepare_chunks([child()], [big])


# Titles in chunks


def test_titles_off_leaves_chunks_as_they_were():
    chunks, parents = [child(title="DBT%20NDA"), recursive(title="")], [parent()]
    assert dumped(prepare_chunks(chunks, parents, False)) == dumped(prepare_chunks(chunks, parents))
    [first, second] = prepare_chunks(chunks, parents)
    assert (first.page_content, second.page_content) == ("child text", "text")
    assert not {"title_in_chunks", "title_missing"} & {*first.metadata, *second.metadata}


def test_title_goes_before_the_chunk_text():
    chunks, parents = [child(title="DBT%20Mutual_NDA")], [parent()]
    before = copy.deepcopy((chunks, parents))
    [plain] = prepare_chunks(chunks, parents)
    [titled] = prepare_chunks(chunks, parents, True)
    assert titled.page_content == "DBT Mutual NDA\n\nchild text"
    # The shown title, the parent and the positions are the same.
    assert titled.metadata == {**plain.metadata, "title_in_chunks": True}
    assert (chunks, parents) == before


@pytest.mark.parametrize("meta", [{}, {"title": ""}, {"title": "___"}, {"title": None}])
def test_no_readable_title(meta):
    [out] = prepare_chunks([child(**meta)], [parent()], True)
    assert out.page_content == "child text"
    assert out.metadata["title_in_chunks"] is True and out.metadata["title_missing"] is True


def test_the_title_counts_towards_the_limit():
    chunks, parents = [child(title="t" * 100)], [parent()]
    [plain] = prepare_chunks(chunks, parents)
    chunks[0].page_content += "x" * (LIMIT - _size(plain) - 50)
    assert len(prepare_chunks(chunks, parents)) == 1
    with pytest.raises(IndexingError, match="c1"):
        prepare_chunks(chunks, parents, True)


def test_a_chunk_that_is_its_own_passage_gets_no_title():
    """As when chunks.jsonl is left from the recursive strategy."""
    with pytest.raises(IndexingError, match="small_to_big.*ragpipe chunk"):
        prepare_chunks([recursive(title="NDA")], [], True)
