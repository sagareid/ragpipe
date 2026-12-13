from ragpipe.config import IngestionConfig
from ragpipe.ingestion.pipeline import ingest_files, discover_files


def by_name(result, name):
    return [d for d in result.documents if d.metadata["source"].endswith(name)]


def test_ingest_all_types(corpus):
    r = ingest_files(IngestionConfig(paths=[corpus]))
    assert {d.metadata["source_type"] for d in r.documents} == {"md", "txt", "html", "docx", "pdf"}
    for d in r.documents:
        assert {"doc_id", "content_hash", "source", "title"} <= d.metadata.keys()


def test_latin1_text(corpus):
    [d] = by_name(ingest_files(IngestionConfig(paths=[corpus])), "sample.txt")
    assert "café" in d.page_content


def test_html_strips_tags(corpus):
    [d] = by_name(ingest_files(IngestionConfig(paths=[corpus])), "sample.html")
    assert "HTML body text." in d.page_content and "<p>" not in d.page_content
    assert d.metadata["title"] == "Sample Page"


def test_pdf_page_metadata(corpus):
    [d] = by_name(ingest_files(IngestionConfig(paths=[corpus])), "sample.pdf")
    assert "PDF page text." in d.page_content and d.metadata["page"] == 0


def test_blank_pdf_skipped(corpus):
    r = ingest_files(IngestionConfig(paths=[corpus]))
    assert by_name(r, "blank.pdf") == []
    assert not any("blank.pdf" in e for e in r.errors)


def test_broken_file_reported_not_fatal(corpus):
    r = ingest_files(IngestionConfig(paths=[corpus]))
    assert any("broken.pdf" in e for e in r.errors)
    assert by_name(r, "sample.md")


def test_excluded_and_unknown_extensions(corpus):
    files = discover_files([corpus], ["*.md", "*.csv"])
    assert [f.name for f in files] == ["sample.md"]


def test_missing_path_is_error(tmp_path):
    r = ingest_files(IngestionConfig(paths=[tmp_path / "nope"]))
    assert r.documents == [] and any("nope" in e for e in r.errors)


def test_symlink_out_of_root_skipped(corpus, tmp_path):
    secret = tmp_path / "secret.md"
    secret.write_text("private key material")
    (corpus / "link.md").symlink_to(secret)
    names = [f.name for f in discover_files([corpus], ["*.md"])]
    assert "secret.md" not in names and "link.md" not in names and "sample.md" in names
