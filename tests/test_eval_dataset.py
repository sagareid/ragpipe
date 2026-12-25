"""LegalBench questions, with their passages found again in the cleaned documents.

The benchmark files and corpora here are invented. Only ``test_real_subset`` reads the real one.
"""

import json
from pathlib import Path

import pytest

from ragpipe.config import Config, IngestionConfig, load_config
from ragpipe.documents import clean_text
from ragpipe.evaluation.legalbench import load_items
from ragpipe.evaluation.retrieval import score_retrieval
from ragpipe.ingestion.pipeline import ingest_files
from ragpipe.io import read_jsonl, write_jsonl
from ragpipe.query.retrieve import Source

REPO = Path(__file__).resolve().parents[1]


def snippet(raw, file_path, answer, nth=0):
    """A benchmark snippet for the ``nth`` occurrence of ``answer`` in the raw file."""
    start = -1
    for _ in range(nth + 1):
        start = raw.index(answer, start + 1)
    return {"file_path": file_path, "span": [start, start + len(answer)], "answer": answer}


def setup(tmp_path, files, benchmarks, not_ingested=()):
    """Write a corpus, ingest it, write the benchmark files and return the config."""
    root = tmp_path / "corpus"
    for name, raw in {**files, **dict(not_ingested)}.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw.encode("utf-8"))  # exactly these characters, on any system
    documents = ingest_files(IngestionConfig(paths=[root / name for name in files])).documents
    write_jsonl(tmp_path / "data" / "documents.jsonl", documents)
    paths = []
    for name, tests in benchmarks.items():
        path = tmp_path / "benchmarks" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"tests": [{"query": q, "snippets": s} for q, s in tests]}),
                        encoding="utf-8")
        paths.append(str(path))
    return Config.model_validate({
        "output_dir": str(tmp_path / "data"),
        "evaluation": {"benchmarks": paths, "corpus_root": str(root)}})


def cleaned(tmp_path, name):
    """(source, text) of the indexed document for a corpus file."""
    source = str((tmp_path / "corpus" / name).resolve())
    [doc] = [d for d in read_jsonl(tmp_path / "data" / "documents.jsonl")
             if d.metadata["source"] == source]
    return source, doc.page_content


def test_span_remapped_after_cleaning(tmp_path):
    raw = "Terms\n\n\n\n\n   Intro    text.\n\n\n\nThe answer   is\tforty two.   \nEnd.\n"
    part = snippet(raw, "set/a.txt", "answer   is\tforty two.")
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("How many?", [part])]})

    [item], skipped = load_items(cfg)

    source, text = cleaned(tmp_path, "set/a.txt")
    [span] = item.spans
    assert skipped == []
    assert (item.question, item.benchmark) == ("How many?", "set")
    assert (span.source, span.text) == (source, "answer is forty two.")
    assert text[span.start:span.end] == span.text
    assert span.start != part["span"][0]


def test_offsets_count_untranslated_newlines(tmp_path):
    """Offsets are into the file as it is: \\r\\n counts as two characters."""
    raw = "one\r\n" * 30 + "Pay the fee.\r\nPay the fee.\r\n" + "two\r\n" * 3
    part = snippet(raw, "set/a.txt", "Pay the fee.", nth=1)
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("q", [part])]})

    [item], skipped = load_items(cfg)

    _, text = cleaned(tmp_path, "set/a.txt")
    assert skipped == []
    assert item.spans[0].start == text.rindex("Pay the fee.")


@pytest.mark.parametrize("nth", [0, 1, 2])
def test_repeated_text_uses_nearest(tmp_path, nth):
    filler = "Other     words    go     here.\n\n\n\n\n"
    raw = f"Fee applies.\n{filler * 4}Fee applies.\n{filler * 4}Fee applies.\n"
    part = snippet(raw, "set/a.txt", "Fee applies.", nth)
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("q", [part])]})

    [item], _ = load_items(cfg)

    _, text = cleaned(tmp_path, "set/a.txt")
    wanted = -1
    for _ in range(nth + 1):
        wanted = text.index("Fee applies.", wanted + 1)
    assert item.spans[0].start == wanted


def test_duplicate_file_uses_kept_copy(tmp_path):
    raw = "Confidential   information stays confidential.\n"
    # The same text once cleaned, so only one of the two files is kept: a.txt, the first.
    copy = "Confidential information   stays confidential.\n\n"
    part = snippet(copy, "set/b.txt", "stays confidential.")
    cfg = setup(tmp_path, {"set/a.txt": raw, "set/b.txt": copy}, {"set": [("q", [part])]})

    [item], skipped = load_items(cfg)

    source, text = cleaned(tmp_path, "set/a.txt")
    [span] = item.spans
    assert skipped == []
    assert span.source == source
    assert text[span.start:span.end] == "stays confidential."
    kept = Source(text=text, source=source, title="a", start_index=0, score=1.0, chunk_ids=["c"])
    assert score_retrieval([kept], item)["recall"] == 1.0


def test_file_not_indexed_is_skipped_with_reason(tmp_path):
    raw, other = "Indexed text here.\n", "Never indexed text.\n"
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [
        ("kept?", [snippet(raw, "set/a.txt", "Indexed text")]),
        ("lost?", [snippet(other, "set/other.txt", "Never indexed")]),
    ]}, not_ingested={"set/other.txt": other})

    items, skipped = load_items(cfg)

    assert [i.question for i in items] == ["kept?"]
    [reason] = skipped
    assert "lost?" in reason and "set/other.txt" in reason and "documents.jsonl" in reason


def test_one_lost_passage_skips_the_whole_question(tmp_path):
    raw, other = "Indexed text here.\n", "Never indexed text.\n"
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("both?", [
        snippet(raw, "set/a.txt", "Indexed text"), snippet(other, "set/other.txt", "Never")])]},
        not_ingested={"set/other.txt": other})

    items, skipped = load_items(cfg)

    assert items == [] and len(skipped) == 1


def test_passages_in_two_files(tmp_path):
    first, second = "Alpha clause.\n", "Beta clause.\n"
    cfg = setup(tmp_path, {"set/a.txt": first, "set/b.txt": second}, {"set": [("q", [
        snippet(first, "set/a.txt", "Alpha"), snippet(second, "set/b.txt", "Beta")])]})

    [item], skipped = load_items(cfg)

    assert skipped == []
    assert [Path(s.source).name for s in item.spans] == ["a.txt", "b.txt"]


@pytest.mark.parametrize("change,why", [
    (dict(span=[0, 5], answer="wrong"), "does not match the answer"),
    (dict(span=[5, 999]), "outside the file"),
    (dict(span=[8, 3]), "outside the file"),
    (dict(span=[5, 8], answer="   "), "blank"),
    (dict(file_path="set/none.txt"), "not found"),
])
def test_unusable_passage_is_skipped_with_reason(tmp_path, change, why):
    raw = "Some    text of the file.\n"
    part = {**snippet(raw, "set/a.txt", "text"), **change}
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("q", [part])]})

    items, [reason] = load_items(cfg)

    assert items == [] and why in reason, reason


def test_question_without_passages_is_skipped(tmp_path):
    cfg = setup(tmp_path, {"set/a.txt": "text\n"}, {"set": [("q", [])]})
    items, [reason] = load_items(cfg)
    assert items == [] and "no labelled passages" in reason


def test_file_changed_since_ingestion_is_skipped(tmp_path):
    raw = "The old wording of this clause.\n"
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("q", [
        snippet(raw, "set/a.txt", "wording")])]})
    (tmp_path / "corpus" / "set" / "a.txt").write_text("The old wording, now longer.\n")

    items, [reason] = load_items(cfg)

    assert items == [] and "changed since it was ingested" in reason


def test_passage_lost_in_cleaning_is_skipped(tmp_path):
    """Cleaning turns the ligature into two letters, so half of it cannot be found."""
    raw = "The \ufb01nal offer.\n"
    part = {"file_path": "set/a.txt", "span": [3, 5], "answer": " \ufb01"}
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"set": [("q", [part])]})
    items, skipped = load_items(cfg)
    assert skipped == [] and items[0].spans[0].text == "fi"

    # An accent that joins the letter before it cannot be cut off on its own.
    raw = "Cafe\u0301 rules.\n"
    part = {"file_path": "set/a.txt", "span": [4, 11], "answer": "\u0301 rules"}
    cfg = setup(tmp_path / "other", {"set/a.txt": raw}, {"set": [("q", [part])]})
    items, [reason] = load_items(cfg)
    assert items == [] and "not found in the cleaned text" in reason


def test_ids_are_unique_and_stable(tmp_path):
    raw = "Alpha clause. Beta clause.\n"
    alpha, beta = snippet(raw, "set/a.txt", "Alpha"), snippet(raw, "set/a.txt", "Beta")
    lost = {**alpha, "file_path": "set/none.txt"}
    tests = [("same?", [lost]), ("same?", [beta]), ("same?", [beta]), ("other?", [alpha])]
    cfg = setup(tmp_path, {"set/a.txt": raw}, {"one": tests, "two": [("same?", [alpha])]})

    items, _ = load_items(cfg)

    ids = [i.id for i in items]
    assert len(ids) == 4 and len(set(ids)) == 4
    assert [i.id for i in load_items(cfg)[0]] == ids
    # The first occurrence is skipped here, and the ids of its repeats stay as they were.
    (tmp_path / "corpus" / "set" / "none.txt").write_text(raw)
    everything, skipped = load_items(cfg)
    assert skipped == []
    assert [i.id for i in everything][1:] == ids
    from ragpipe.io import make_id

    assert everything[0].id == make_id("one", "same?")


@pytest.mark.parametrize("content", ["not json", "[]", '{"tests": [{"query": "q"}]}',
                                     '{"tests": [{"query": "q", "snippets": [{}]}]}'])
def test_malformed_benchmark_is_an_error(tmp_path, content):
    cfg = setup(tmp_path, {"set/a.txt": "text\n"}, {"set": []})
    cfg.evaluation.benchmarks[0].write_text(content)
    with pytest.raises(ValueError, match="set.json"):
        load_items(cfg)


def test_two_benchmarks_with_one_name_are_an_error(tmp_path):
    cfg = setup(tmp_path, {"set/a.txt": "text\n"}, {"set": []})
    cfg.evaluation.benchmarks *= 2
    with pytest.raises(ValueError, match="same name"):
        load_items(cfg)


@pytest.mark.parametrize("missing,message", [
    ("benchmark", "set.json"), ("corpus", "corpus_root"), ("documents", "ragpipe ingest"),
    ("block", "evaluation block")])
def test_missing_inputs_are_errors(tmp_path, missing, message):
    cfg = setup(tmp_path, {"set/a.txt": "text\n"}, {"set": []})
    if missing == "benchmark":
        cfg.evaluation.benchmarks[0].unlink()
    elif missing == "corpus":
        cfg.evaluation.corpus_root = tmp_path / "nowhere"
    elif missing == "documents":
        (tmp_path / "data" / "documents.jsonl").unlink()
    else:
        cfg.evaluation = None
    with pytest.raises((FileNotFoundError, ValueError), match=message):
        load_items(cfg)


def test_real_subset(tmp_path, monkeypatch):
    if not (REPO / "corpus" / "legalbenchrag" / "data" / "benchmarks").is_dir():
        pytest.skip("the LegalBench corpus is not in corpus/")
    monkeypatch.chdir(REPO)  # the paths in the config are relative to the repository
    cfg = load_config(REPO / "configs" / "legalbench.yaml",
                      overrides=[f"output_dir={tmp_path}", "observability=null"])
    write_jsonl(tmp_path / "documents.jsonl", ingest_files(cfg.ingestion).documents)

    items, skipped = load_items(cfg)

    assert skipped == []
    assert len(items) == 1171
    assert len({i.id for i in items}) == 1171
    texts = {d.metadata["source"]: d.page_content
             for d in read_jsonl(tmp_path / "documents.jsonl")}
    for item in items:
        for span in item.spans:
            assert span.text == texts[span.source][span.start:span.end]
            assert span.text == clean_text(span.text)
