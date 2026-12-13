import docx
import pytest
from fpdf import FPDF


def _pdf(path, text):
    pdf = FPDF()
    pdf.add_page()
    if text:
        pdf.set_font("Helvetica", size=12)
        pdf.cell(0, 10, text)
    pdf.output(str(path))


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "sample.md").write_text(
        "# Sample\n\nFirst paragraph about retrieval.\n\nSecond paragraph about chunking.\n\n"
        "Third paragraph about embeddings.\n", encoding="utf-8")
    (root / "sample.txt").write_bytes("Un café au lait, s'il vous plaît.".encode("latin-1"))
    (root / "sample.html").write_text(
        "<html><head><title>Sample Page</title></head><body><p>HTML body text.</p></body></html>",
        encoding="utf-8")
    d = docx.Document()
    d.add_paragraph("Docx paragraph text.")
    d.save(str(root / "sample.docx"))
    _pdf(root / "sample.pdf", "PDF page text.")
    _pdf(root / "blank.pdf", "")
    (root / "broken.pdf").write_bytes(b"not a pdf")
    (root / "notes.csv").write_text("a,b\n")
    return root
