# Phase 1 — Ingestion, Web Crawling, Chunking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the `ragpipe` CLI that turns local files (PDF, DOCX, MD/TXT, HTML) and crawled web pages into cleaned LangChain `Document`s and then into chunks, using a user-selected strategy (`recursive` or `small_to_big`), orchestrated as a LangGraph graph.

**Architecture:** LangChain does the work inside each stage (loaders, `RecursiveCharacterTextSplitter`, `Document`); a LangGraph `StateGraph` decides which stages run, runs file ingestion and crawling in parallel, merges them, routes to the configured chunker, validates, and checkpoints to SQLite so failed runs resume. Stages hand data to each other through JSONL files in `output_dir`, never through graph state.

**Tech Stack:** Python 3.12, langgraph + langgraph-checkpoint-sqlite, langchain-core / langchain-community / langchain-text-splitters, pypdf, docx2txt, beautifulsoup4, httpx, trafilatura, protego, pydantic v2, pyyaml, typer; tests: pytest, pytest-asyncio, respx, fpdf2, python-docx.

**Spec:** `docs/superpowers/specs/2026-12-13-rag-pipeline-design.md` (sections "Phase 1" through "Verification"; phases 2–3 get their own plans).

## Global Constraints

- Python `>=3.12`, src layout, package `ragpipe`, console script `ragpipe = "ragpipe.cli:app"`; venv at `.venv` (`python3 -m venv .venv`; uv is not installed).
- Every stage passes `langchain_core.documents.Document`; no custom document classes.
- No paid services and no API keys in phase 1. No OpenAI packages.
- Crawler: generic User-Agent `ragpipe-crawler/0.1` (no personal details), honors robots.txt, never requests a host outside `allowed_domains`.
- Stage outputs live in `output_dir` (default `data/`): `documents.files.jsonl`, `documents.web.jsonl`, `documents.jsonl`, `chunks.jsonl`, `parents.jsonl` (small_to_big only), `checkpoints.sqlite`. `data/`, `.env`, `.env.*`, `.venv/` are gitignored.
- Source-document metadata contract: `doc_id`, `source` (path or URL), `source_type` (`pdf|docx|md|txt|html|web`), `title`, `content_hash`, plus loader metadata (e.g. `page`).
- Chunk metadata contract: source metadata + `chunk_id`, `chunk_index`, `start_index` (absolute offset into the source document's text), `strategy`; small_to_big adds `level` (`parent|child`) and `parent_id` (children only).
- IDs are deterministic (sha256-based): re-running on unchanged input yields identical `doc_id`/`chunk_id` (phase 2's LangChain Indexing API depends on this).
- Config is YAML validated by pydantic with `extra="forbid"`; CLI `--strategy` and repeatable `--set dotted.key=value` override it.
- Tests that need the internet are marked `@pytest.mark.network` and deselected by default.

**Spec deviations (decided here):**
- User documents live in `./corpus`, not `./docs` (`docs/` holds project docs).
- Text cleaning lives in `ragpipe/documents.py` (shared by files and web), not `ingestion/cleaning.py`; small_to_big lives in `chunking/strategies.py` next to recursive.
- `length_fn: tokens` counts tokens with the **embedding model's tokenizer** (`Qwen/Qwen3-Embedding-0.6B` via `transformers`, optional extra `tokens`), not tiktoken, so chunk sizes match what phase 2 embeds.
- No "skip hashes already in documents.jsonl": each run rebuilds the documents from the sources and deduplicates by content within the run. Incremental embedding is phase 2's job (Indexing API).
- Redirects are followed manually so an off-domain redirect is never requested.

## Review Focus

1. **Scanned/blank PDFs and empty files** → yield no document and no crash; never produce empty chunks. (Task 3: `test_blank_pdf_skipped`; Task 4: `test_no_empty_chunks`.)
2. **One corrupt file in a folder** → reported in `errors`, the rest still ingested, exit code 0. (Task 3: `test_broken_file_reported_not_fatal`; Task 9: `test_run_with_broken_file_exits_zero`.)
3. **Crawler meets non-HTML links, off-domain links or redirects, and flaky 5xx** → skips non-HTML, never contacts other domains, retries 5xx. (Task 7: `test_skips_pdf`, `test_never_leaves_domain`, `test_offdomain_redirect_not_followed`, `test_retries_5xx`.)
4. **Config mistakes** (typo in strategy, child ≥ parent size, unknown key, overlap ≥ size) → a clear error naming the field, before any work starts. (Task 1: `test_bad_strategy`, `test_child_not_smaller_than_parent`, `test_unknown_key_rejected`, `test_overlap_must_be_smaller`; Task 9: `test_cli_bad_strategy`.)
5. **`ragpipe chunk` before anything was ingested** → a message telling the user to run `ragpipe ingest`/`crawl` first, exit code 2, no traceback. (Task 9: `test_chunk_without_documents`.)

---

### Task 1: Project skeleton and config

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/ragpipe/__init__.py`, `src/ragpipe/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces (`ragpipe.config`):
  - `IngestionConfig(paths: list[Path] = [], include: list[str] = ["*.pdf","*.docx","*.md","*.txt","*.html","*.htm"])`
  - `CrawlingConfig(seeds: list[str] = [], sitemaps: list[str] = [], max_depth: int = 2 (ge=0), max_pages: int = 200 (ge=1), allowed_domains: list[str] = [], include_patterns: list[str] = [], exclude_patterns: list[str] = [], concurrency: int = 5 (ge=1), delay_s: float = 0.5 (ge=0), timeout_s: float = 20, retries: int = 2 (ge=0), user_agent: str = "ragpipe-crawler/0.1", respect_robots: bool = True)`
  - `RecursiveParams(chunk_size: int = 800 (ge=1), chunk_overlap: int = 100 (ge=0), separators: list[str] | Literal["markdown"] | None = None)`; validator message: `"chunk_overlap must be smaller than chunk_size"`.
  - `SmallToBigParams(parent_chunk_size: int = 1024, parent_overlap: int = 0, child_chunk_size: int = 256, child_overlap: int = 32)` (sizes ge=1, overlaps ge=0); validator messages: `"child_chunk_size must be smaller than parent_chunk_size"`, `"parent_overlap must be smaller than parent_chunk_size"`, `"child_overlap must be smaller than child_chunk_size"`.
  - `ChunkingConfig(strategy: Literal["recursive","small_to_big"] = "recursive", length_fn: Literal["chars","tokens"] = "chars", tokenizer: str = "Qwen/Qwen3-Embedding-0.6B", params: RecursiveParams | SmallToBigParams = RecursiveParams())`; a `model_validator(mode="before")` validates the raw `params` dict with the model matching `strategy` (missing/empty → that model's defaults); for an unknown strategy it leaves `params` alone so the `strategy` Literal error is what the user sees.
  - `Config(ingestion: IngestionConfig, crawling: CrawlingConfig, chunking: ChunkingConfig, output_dir: Path = Path("data"))`, all sections defaulted.
  - `load_config(path: Path, overrides: Sequence[str] = (), strategy: str | None = None) -> Config`
  - `apply_overrides(data: dict, overrides: Sequence[str]) -> dict` — each override `"a.b.c=value"`, value parsed with `yaml.safe_load`, intermediate dicts created.
- All models use `ConfigDict(extra="forbid")`.

- [ ] **Step 1: Create `pyproject.toml`, `.gitignore`, package `__init__.py`**

`pyproject.toml`: setuptools build, `requires-python = ">=3.12"`, deps from Tech Stack (runtime list) plus `chardet` (needed by `TextLoader(autodetect_encoding=True)`) and `lxml` (`BSHTMLLoader`'s default parser), extras `tokens = ["transformers"]`, `dev = ["pytest","pytest-asyncio","respx","fpdf2","python-docx"]`, script `ragpipe = "ragpipe.cli:app"`, `[tool.pytest.ini_options]` with `asyncio_mode = "auto"`, `markers = ["network: needs internet"]`, `addopts = "-m 'not network'"`, `testpaths = ["tests"]`. `.gitignore`: `.venv/`, `data/`, `.env`, `.env.*`, `__pycache__/`, `*.egg-info/`, `.pytest_cache/`.

Run: `python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'`
Expected: installs without errors.

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_config.py
import pytest
from pathlib import Path
from pydantic import ValidationError
from ragpipe.config import load_config, apply_overrides, SmallToBigParams, RecursiveParams

def write(tmp_path, text):
    p = tmp_path / "c.yaml"; p.write_text(text); return p

def test_defaults_from_empty_file(tmp_path):
    cfg = load_config(write(tmp_path, "{}"))
    assert cfg.output_dir == Path("data")
    assert cfg.chunking.strategy == "recursive"
    assert isinstance(cfg.chunking.params, RecursiveParams)
    assert cfg.crawling.user_agent == "ragpipe-crawler/0.1"

def test_small_to_big_params(tmp_path):
    cfg = load_config(write(tmp_path, "chunking: {strategy: small_to_big, params: {child_chunk_size: 200}}"))
    assert isinstance(cfg.chunking.params, SmallToBigParams)
    assert cfg.chunking.params.parent_chunk_size == 1024 and cfg.chunking.params.child_chunk_size == 200

def test_set_override(tmp_path):
    cfg = load_config(write(tmp_path, "{}"), overrides=["chunking.params.chunk_size=300", "crawling.max_depth=0"])
    assert cfg.chunking.params.chunk_size == 300 and cfg.crawling.max_depth == 0

def test_strategy_switch_resets_params(tmp_path):
    p = write(tmp_path, "chunking: {strategy: recursive, params: {chunk_size: 500}}")
    cfg = load_config(p, strategy="small_to_big")
    assert isinstance(cfg.chunking.params, SmallToBigParams)

def test_apply_overrides_creates_nested():
    assert apply_overrides({}, ["a.b=[1, 2]"]) == {"a": {"b": [1, 2]}}

def test_bad_strategy(tmp_path):
    with pytest.raises(ValidationError, match="strategy"):
        load_config(write(tmp_path, "chunking: {strategy: recursiv}"))

def test_child_not_smaller_than_parent(tmp_path):
    with pytest.raises(ValidationError, match="child_chunk_size must be smaller than parent_chunk_size"):
        load_config(write(tmp_path, "chunking: {strategy: small_to_big, params: {parent_chunk_size: 200, child_chunk_size: 200}}"))

def test_overlap_must_be_smaller(tmp_path):
    with pytest.raises(ValidationError, match="chunk_overlap"):
        load_config(write(tmp_path, "chunking: {params: {chunk_size: 100, chunk_overlap: 100}}"))

def test_unknown_key_rejected(tmp_path):
    with pytest.raises(ValidationError, match="chunk_szie"):
        load_config(write(tmp_path, "chunking: {params: {chunk_szie: 100}}"))
```

- [ ] **Step 3: Run to verify failure**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.config`.

- [ ] **Step 4: Implement `ragpipe/config.py`** per the Interfaces block. `load_config`: `yaml.safe_load` (None → `{}`); if `strategy` is given and differs from the file's `chunking.strategy`, set it and drop `chunking.params`; then `apply_overrides`; then `Config.model_validate`.

- [ ] **Step 5: Run to verify pass**

Run: `.venv/bin/pytest tests/test_config.py -v`
Expected: 9 passed.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml .gitignore src/ragpipe/__init__.py src/ragpipe/config.py tests/test_config.py
git commit -m "feat: project skeleton and validated YAML config"
```

---

### Task 2: Document helpers and JSONL I/O

**Files:**
- Create: `src/ragpipe/io.py`, `src/ragpipe/documents.py`
- Test: `tests/test_documents.py`

**Interfaces:**
- Produces (`ragpipe.io`):
  - `content_hash(text: str) -> str` — sha256 hex of UTF-8 text.
  - `make_id(*parts: str) -> str` — first 32 hex chars of sha256 over parts joined with `"\x1f"`.
  - `write_jsonl(path: Path, docs: Iterable[Document]) -> int` — one `{"page_content", "metadata"}` object per line, UTF-8, `ensure_ascii=False`; writes to `path.with_suffix(".tmp")` then `os.replace` (atomic); creates parent dir; returns count.
  - `read_jsonl(path: Path) -> list[Document]`
- Produces (`ragpipe.documents`):
  - `clean_text(text: str) -> str` — NFKC normalize; `\r\n`/`\r` → `\n`; runs of spaces/tabs → one space; strip each line; 3+ newlines → 2; strip ends.
  - `finalize_documents(docs: Iterable[Document], source_type: str) -> list[Document]` — cleans text, drops docs empty after cleaning, sets `source_type`, `content_hash`, `doc_id = make_id(source, str(page or ""), content_hash)`, `title` (keep existing, else file stem or URL), and drops later docs whose `content_hash` was already seen (first wins). Input metadata is copied, not mutated.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_documents.py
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_documents.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.io`.

- [ ] **Step 3: Implement `ragpipe/io.py` and `ragpipe/documents.py`** per the Interfaces block.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_documents.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/io.py src/ragpipe/documents.py tests/test_documents.py
git commit -m "feat: document cleaning, stable ids and JSONL io"
```

---

### Task 3: File ingestion with LangChain loaders

**Files:**
- Create: `src/ragpipe/ingestion/__init__.py`, `src/ragpipe/ingestion/loaders.py`, `src/ragpipe/ingestion/pipeline.py`, `tests/conftest.py`
- Test: `tests/test_ingestion.py`

**Interfaces:**
- Consumes: `IngestionConfig` (Task 1), `finalize_documents` (Task 2).
- Produces:
  - `ragpipe.ingestion.loaders.LOADERS: dict[str, Callable[[Path], BaseLoader]]` — `.pdf` → `PyPDFLoader`; `.docx` → `Docx2txtLoader`; `.md`, `.txt` → `TextLoader(path, autodetect_encoding=True)`; `.html`, `.htm` → `BSHTMLLoader(path, open_encoding="utf-8", get_text_separator="\n")`.
  - `ragpipe.ingestion.loaders.source_type_for(path: Path) -> str` — extension without dot, `htm` → `html`.
  - `ragpipe.ingestion.pipeline.discover_files(paths: list[Path], include: list[str]) -> list[Path]` — files given directly or found recursively under dirs, matching any `include` glob by name, with a known extension; sorted, unique.
  - `ragpipe.ingestion.pipeline.IngestResult(documents: list[Document], errors: list[str])` (dataclass)
  - `ragpipe.ingestion.pipeline.ingest_files(cfg: IngestionConfig) -> IngestResult` — loads each file (`lazy_load`), `finalize_documents` per file, then dedupes across files by `content_hash`; a file that raises adds `f"{path}: {exc}"` to `errors` and the run continues. A missing configured path adds an error.
- `tests/conftest.py` fixture `corpus(tmp_path) -> Path` creating: `sample.md` (heading + 3 paragraphs), `sample.txt` (Latin-1 bytes containing `café`), `sample.html` (`<html><head><title>Sample Page</title></head><body><p>HTML body text.</p></body></html>`), `sample.docx` (python-docx, one paragraph `Docx paragraph text.`), `sample.pdf` (fpdf2, one page `PDF page text.`), `blank.pdf` (fpdf2, one empty page), `broken.pdf` (bytes `b"not a pdf"`), `notes.csv` (`a,b`).

- [ ] **Step 1: Write the fixture and failing tests**

```python
# tests/test_ingestion.py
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_ingestion.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.ingestion`.

- [ ] **Step 3: Implement `loaders.py` and `pipeline.py`** per the Interfaces block. Title for HTML comes from `BSHTMLLoader`'s `title` metadata; others fall back to file stem in `finalize_documents`.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_ingestion.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/ingestion tests/conftest.py tests/test_ingestion.py
git commit -m "feat: file ingestion for pdf, docx, md, txt, html"
```

---

### Task 4: Recursive chunking, strategy registry, chunk pipeline

**Files:**
- Create: `src/ragpipe/chunking/__init__.py`, `src/ragpipe/chunking/splitters.py`, `src/ragpipe/chunking/strategies.py`, `src/ragpipe/chunking/pipeline.py`
- Test: `tests/test_chunking_recursive.py`

**Interfaces:**
- Consumes: `ChunkingConfig`, `RecursiveParams` (Task 1); `read_jsonl`, `write_jsonl`, `make_id`, `content_hash` (Task 2).
- Produces:
  - `splitters.length_function(chunking: ChunkingConfig) -> Callable[[str], int]` — `len` for `chars`; for `tokens`, `len(tokenizer.encode(text, add_special_tokens=False))` with `transformers.AutoTokenizer.from_pretrained(chunking.tokenizer)` cached per name (`functools.lru_cache`); clear `ImportError` message `install with: pip install -e '.[tokens]'` if transformers is missing.
  - `splitters.build_splitter(chunking: ChunkingConfig, chunk_size: int, chunk_overlap: int, separators: list[str] | str | None = None) -> RecursiveCharacterTextSplitter` — `add_start_index=True`, `length_function=length_function(chunking)`; `"markdown"` → `RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN)`.
  - `strategies.ChunkOutput(chunks: list[Document], parents: list[Document])` (dataclass, `parents` default empty)
  - `strategies.CHUNKERS: dict[str, Callable[[list[Document], ChunkingConfig], ChunkOutput]]` and decorator `strategies.register(name: str)`.
  - `strategies.chunk_recursive(docs, chunking) -> ChunkOutput` registered as `"recursive"`. Each chunk: copy of doc metadata + `strategy="recursive"`, `chunk_index` (0-based per doc), `start_index` (absolute), `chunk_id = make_id(doc_id, strategy, str(start_index), content_hash(text))`. Chunks that are empty after strip are dropped.
  - `pipeline.ChunkResult(chunks_path: Path, parents_path: Path | None, n_chunks: int, n_parents: int)` (dataclass)
  - `pipeline.run_chunking(documents_path: Path, out_dir: Path, chunking: ChunkingConfig) -> ChunkResult` — raises `FileNotFoundError(f"{documents_path} not found - run `ragpipe ingest` or `ragpipe crawl` first")` when missing; writes `chunks.jsonl`; writes `parents.jsonl` only if parents exist, otherwise deletes a stale one.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_chunking_recursive.py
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
    docs = tmp_path / "documents.jsonl"; write_jsonl(docs, [DOC])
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
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_chunking_recursive.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.chunking`.

- [ ] **Step 3: Implement `splitters.py`, `strategies.py` (registry + `chunk_recursive`), `pipeline.py`** per the Interfaces block.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_chunking_recursive.py -v`
Expected: 8 passed, 1 deselected.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/chunking tests/test_chunking_recursive.py
git commit -m "feat: recursive chunking with strategy registry"
```

---

### Task 5: Small-to-big chunking and chunk validation

**Files:**
- Modify: `src/ragpipe/chunking/strategies.py`
- Create: `src/ragpipe/chunking/validate.py`
- Test: `tests/test_chunking_small_to_big.py`

**Interfaces:**
- Consumes: `build_splitter`, `length_function`, `ChunkOutput`, `register` (Task 4); `SmallToBigParams` (Task 1).
- Produces:
  - `strategies.chunk_small_to_big(docs, chunking) -> ChunkOutput` registered as `"small_to_big"`. Parents: split each doc with `parent_chunk_size/parent_overlap`; metadata = doc metadata + `strategy`, `level="parent"`, `chunk_index`, `start_index`, `chunk_id` (same formula as Task 4, strategy `"small_to_big"`). Children: split each parent with `child_chunk_size/child_overlap`; metadata = doc metadata + `strategy`, `level="child"`, `parent_id` (= parent's `chunk_id`), `chunk_index` (0-based per doc, across parents), `start_index = parent.start_index + offset_in_parent`, `chunk_id = make_id(parent_id, "child", str(start_index), content_hash(text))`. `chunks` = children, `parents` = parents.
  - `validate.validate_chunks(documents_path: Path, chunks_path: Path, parents_path: Path | None, chunking: ChunkingConfig) -> list[str]` — returns error strings (empty list = valid) for: chunk text not equal to its source doc's text at `start_index` (looked up by `doc_id`); chunk longer than its limit by `length_function` (`chunk_size`, `child_chunk_size`, or `parent_chunk_size` for parents); child whose `parent_id` is not in `parents.jsonl`; duplicate `chunk_id`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_chunking_small_to_big.py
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
    docs = tmp_path / "documents.jsonl"; write_jsonl(docs, [DOC])
    res = run_chunking(docs, tmp_path, CFG)
    assert res.parents_path is not None and res.n_parents > 0
    assert validate_chunks(docs, res.chunks_path, res.parents_path, CFG) == []

def test_validate_detects_bad_parent_and_offset(tmp_path):
    docs = tmp_path / "documents.jsonl"; write_jsonl(docs, [DOC])
    res = run_chunking(docs, tmp_path, CFG)
    chunks = read_jsonl(res.chunks_path)
    chunks[0].metadata["parent_id"] = "missing"
    chunks[1].metadata["start_index"] += 1
    write_jsonl(res.chunks_path, chunks)
    errors = validate_chunks(docs, res.chunks_path, res.parents_path, CFG)
    assert any("parent_id" in e for e in errors) and any("start_index" in e for e in errors)

def test_validate_detects_oversize(tmp_path):
    docs = tmp_path / "documents.jsonl"; write_jsonl(docs, [DOC])
    cfg = ChunkingConfig(strategy="recursive", params={"chunk_size": 200, "chunk_overlap": 0})
    res = run_chunking(docs, tmp_path, cfg)
    small = ChunkingConfig(strategy="recursive", params={"chunk_size": 50, "chunk_overlap": 0})
    assert any("too long" in e for e in validate_chunks(docs, res.chunks_path, None, small))
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_chunking_small_to_big.py -v`
Expected: FAIL — `KeyError: 'small_to_big'`.

- [ ] **Step 3: Implement `chunk_small_to_big` and `validate_chunks`** per the Interfaces block. Error message wording must include the field name (`parent_id`, `start_index`) or `too long`, plus the `chunk_id`.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_chunking_small_to_big.py tests/test_chunking_recursive.py -v`
Expected: all passed (1 deselected).

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/chunking tests/test_chunking_small_to_big.py
git commit -m "feat: small-to-big chunking and chunk validation"
```

---

### Task 6: Crawler building blocks (URLs, robots, sitemaps, extraction)

**Files:**
- Create: `src/ragpipe/crawling/__init__.py`, `src/ragpipe/crawling/urls.py`, `src/ragpipe/crawling/robots.py`, `src/ragpipe/crawling/sitemap.py`, `src/ragpipe/crawling/extract.py`
- Test: `tests/test_crawling_parts.py`

**Interfaces:**
- Produces:
  - `urls.normalize_url(url: str, base: str | None = None) -> str | None` — resolves relative to `base`, keeps only `http`/`https`, lowercases scheme and host, drops default port and fragment, resolves `..`, keeps query; `None` for `mailto:`, `javascript:`, `tel:` or unparsable.
  - `urls.in_allowed_domains(url: str, domains: list[str]) -> bool` — host equals a domain or ends with `"." + domain`.
  - `robots.RobotsCache(client: httpx.AsyncClient, user_agent: str)` with `async allowed(url: str) -> bool` — fetches `{scheme}://{host}/robots.txt` once per origin (cached), parses with `protego.Protego.parse`; non-200 or network error → allow all.
  - `sitemap.parse_sitemap(xml: str) -> tuple[list[str], list[str]]` — `(page_urls, child_sitemap_urls)` from `<urlset>` / `<sitemapindex>` `<loc>` elements, namespace-agnostic.
  - `sitemap.collect_sitemap_urls(client: httpx.AsyncClient, url: str, limit: int) -> list[str]` (async) — follows sitemap indexes up to 3 levels, stops at `limit` page URLs, skips sitemaps that fail to fetch or parse. Plain XML only (`.gz` not supported — documented in README).
  - `extract.extract_page(url: str, html: str, fetched_at: str) -> tuple[Document | None, list[str]]` — main text via `trafilatura.extract(html, url=url, include_comments=False)`, title via `trafilatura.extract_metadata(html)` (fallback: URL); metadata `source=url`, `url`, `title`, `fetched_at`; `None` document when no text. Links: every `a[href]` from BeautifulSoup, passed through `normalize_url(href, base=url)`, `None`s dropped, order kept, de-duplicated.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_crawling_parts.py
import httpx, respx
from ragpipe.crawling.urls import normalize_url, in_allowed_domains
from ragpipe.crawling.robots import RobotsCache
from ragpipe.crawling.sitemap import parse_sitemap
from ragpipe.crawling.extract import extract_page

def test_normalize_url():
    assert normalize_url("HTTP://Example.com:80/a/../b#frag") == "http://example.com/b"
    assert normalize_url("c?x=1", base="https://example.com/a/b") == "https://example.com/a/c?x=1"
    assert normalize_url("mailto:a@b.c") is None and normalize_url("javascript:void(0)") is None

def test_allowed_domains():
    assert in_allowed_domains("https://docs.example.com/x", ["example.com"])
    assert not in_allowed_domains("https://evil-example.com/", ["example.com"])

def test_parse_sitemap():
    urlset = '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><url><loc>https://e.com/a</loc></url></urlset>'
    index = '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"><sitemap><loc>https://e.com/s2.xml</loc></sitemap></sitemapindex>'
    assert parse_sitemap(urlset) == (["https://e.com/a"], [])
    assert parse_sitemap(index) == ([], ["https://e.com/s2.xml"])

@respx.mock
async def test_robots():
    respx.get("https://e.com/robots.txt").respond(200, text="User-agent: *\nDisallow: /private")
    respx.get("https://f.com/robots.txt").respond(404)
    async with httpx.AsyncClient() as c:
        r = RobotsCache(c, "ragpipe-crawler/0.1")
        assert await r.allowed("https://e.com/public") and not await r.allowed("https://e.com/private/x")
        assert await r.allowed("https://f.com/anything")
    assert respx.calls.call_count == 2  # cached per origin

ARTICLE = ("<html><head><title>Guide</title></head><body><nav><a href='/home'>Home</a></nav>"
           "<article><h1>Guide</h1><p>" + "Chunking splits long documents into retrievable pieces. " * 8 +
           "</p><a href='/next#top'>Next</a> <a href='mailto:x@y.z'>mail</a></article></body></html>")

def test_extract_page():
    doc, links = extract_page("https://e.com/guide", ARTICLE, "2026-12-13T00:00:00Z")
    assert "Chunking splits long documents" in doc.page_content
    assert doc.metadata["source"] == "https://e.com/guide" and doc.metadata["title"] == "Guide"
    assert links == ["https://e.com/home", "https://e.com/next"]

def test_extract_empty_page():
    doc, links = extract_page("https://e.com/x", "<html><body></body></html>", "t")
    assert doc is None and links == []
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_crawling_parts.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.crawling`.

- [ ] **Step 3: Implement the four modules** per the Interfaces block.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_crawling_parts.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/crawling tests/test_crawling_parts.py
git commit -m "feat: crawler url, robots, sitemap and extraction helpers"
```

---

### Task 7: `WebCrawlerLoader` (async crawl as a LangChain loader)

**Files:**
- Create: `src/ragpipe/crawling/web_loader.py`
- Test: `tests/test_web_loader.py`

**Interfaces:**
- Consumes: `CrawlingConfig` (Task 1); everything in Task 6; `finalize_documents` (Task 2).
- Produces:
  - `web_loader.CrawlResult(documents: list[Document], errors: list[str])` (dataclass)
  - `web_loader.WebCrawlerLoader(config: CrawlingConfig)` subclassing `langchain_core.document_loaders.BaseLoader`:
    - `async acrawl(self) -> CrawlResult` — documents already passed through `finalize_documents(..., "web")`.
    - `lazy_load(self) -> Iterator[Document]` — `asyncio.run(self.acrawl())`, stores `self.errors`, yields documents.

**Crawl rules (decisions the implementer cannot infer):**
- `allowed_domains` empty → hosts of `seeds` + `sitemaps`.
- Frontier = seeds (depth 0) + `collect_sitemap_urls` results (depth 0, limit `max_pages`). A URL is enqueued only if normalized, unseen, in allowed domains, matches any `include_patterns` (if set), matches no `exclude_patterns` (`re.search`), and robots allows it (when `respect_robots`).
- Workers: `concurrency` tasks over an `asyncio.Queue`; finish with `queue.join()` then cancel workers. Stop enqueuing/fetching once `max_pages` HTML pages were fetched.
- Politeness: per-host `asyncio.Lock` + last-request time; wait until `delay_s` has passed since the previous request to that host.
- Fetch: `httpx.AsyncClient(follow_redirects=False, timeout=timeout_s, headers={"User-Agent": user_agent})`. 3xx → normalize `Location` against the URL and enqueue it at the same depth (normal enqueue rules apply, so off-domain redirects are dropped). 5xx or transport error → retry up to `retries` times with backoff `delay_s * 2**attempt`; still failing → error `"{url}: {reason}"`. 4xx → error, no retry. `Content-Type` not `text/html`/`application/xhtml+xml` → skipped silently.
- Links from a page are enqueued at `depth + 1` only if `depth < max_depth`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_web_loader.py
import httpx, pytest, respx
from ragpipe.config import CrawlingConfig
from ragpipe.crawling.web_loader import WebCrawlerLoader

BODY = "Retrieval augmented generation needs good chunks. " * 6

def page(title, links=()):
    a = "".join(f"<a href='{l}'>x</a>" for l in links)
    return f"<html><head><title>{title}</title></head><body><article><p>{title}. {BODY}</p>{a}</article></body></html>"

def html(text):
    return httpx.Response(200, text=text, headers={"Content-Type": "text/html; charset=utf-8"})

def cfg(**kw):
    return CrawlingConfig(**{"seeds": ["https://e.com/"], "delay_s": 0, "retries": 1, "max_depth": 2, **kw})

def titles(docs):
    return sorted(d.metadata["title"] for d in docs)

@pytest.fixture
def site():
    with respx.mock(assert_all_called=False) as m:
        m.get("https://e.com/robots.txt", name="robots").respond(200, text="User-agent: *\nDisallow: /private")
        m.get("https://e.com/", name="home").mock(return_value=html(page("Home",
            ["/a", "/b", "/private/c", "https://other.com/x", "/file.pdf", "/moved"])))
        m.get("https://e.com/a", name="a").mock(return_value=html(page("A", ["/a/deep"])))
        m.get("https://e.com/a/deep", name="deep").mock(return_value=html(page("Deep")))
        m.get("https://e.com/b", name="b").mock(side_effect=[httpx.Response(503), html(page("B"))])
        m.get("https://e.com/private/c", name="private").mock(return_value=html(page("Private")))
        m.get("https://e.com/file.pdf", name="pdf").respond(200, content=b"%PDF", headers={"Content-Type": "application/pdf"})
        m.get("https://e.com/moved", name="moved").respond(301, headers={"Location": "https://other.com/landing"})
        m.route(host="other.com", name="other").respond(200)
        yield m

async def test_crawls_within_depth(site):
    r = await WebCrawlerLoader(cfg(max_depth=1)).acrawl()
    assert titles(r.documents) == ["A", "B", "Home"]
    assert not site["deep"].called

async def test_depth_two_reaches_deep(site):
    r = await WebCrawlerLoader(cfg(max_depth=2)).acrawl()
    assert "Deep" in titles(r.documents)

async def test_respects_robots(site):
    await WebCrawlerLoader(cfg()).acrawl()
    assert not site["private"].called

async def test_never_leaves_domain(site):
    await WebCrawlerLoader(cfg()).acrawl()
    assert not site["other"].called

async def test_offdomain_redirect_not_followed(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert site["moved"].called and not site["other"].called
    assert all("other.com" not in d.metadata["source"] for d in r.documents)

async def test_skips_pdf(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert site["pdf"].called
    assert all(not d.metadata["source"].endswith(".pdf") for d in r.documents)
    assert not any("file.pdf" in e for e in r.errors)

async def test_retries_5xx(site):
    r = await WebCrawlerLoader(cfg()).acrawl()
    assert "B" in titles(r.documents) and site["b"].call_count == 2

async def test_max_pages(site):
    r = await WebCrawlerLoader(cfg(max_pages=2)).acrawl()
    assert len(r.documents) <= 2

async def test_sitemap_only(site):
    site.get("https://e.com/sitemap.xml", name="sitemap").respond(200, text=(
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
        '<url><loc>https://e.com/a</loc></url><url><loc>https://e.com/b</loc></url></urlset>'))
    r = await WebCrawlerLoader(cfg(seeds=[], sitemaps=["https://e.com/sitemap.xml"], max_depth=0)).acrawl()
    assert titles(r.documents) == ["A", "B"]

def test_lazy_load_is_langchain_loader(site):
    docs = WebCrawlerLoader(cfg(max_depth=0)).load()
    assert [d.metadata["source_type"] for d in docs] == ["web"]
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_web_loader.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.crawling.web_loader`.

- [ ] **Step 3: Implement `WebCrawlerLoader`** following the crawl rules above.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_web_loader.py -v`
Expected: 10 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/crawling/web_loader.py tests/test_web_loader.py
git commit -m "feat: async web crawler as a LangChain loader"
```

---

### Task 8: LangGraph ingestion graph with checkpointing

**Files:**
- Create: `src/ragpipe/graph/__init__.py`, `src/ragpipe/graph/state.py`, `src/ragpipe/graph/nodes.py`, `src/ragpipe/graph/builder.py`
- Test: `tests/test_graph.py`

**Interfaces:**
- Consumes: `Config` (Task 1), `write_jsonl`/`read_jsonl` (Task 2), `finalize_documents` (Task 2), `ingest_files` (Task 3), `CHUNKERS`/`run_chunking` (Tasks 4–5), `validate_chunks` (Task 5), `WebCrawlerLoader` (Task 7).
- Produces:
  - `state.PipelineState(TypedDict, total=False)`: `config: dict` (the `Config.model_dump(mode="json")`), `stages: list[str]` (subset of `"ingest","crawl","chunk"`), `files_docs_path: str | None`, `web_docs_path: str | None`, `documents_path: str`, `chunks_path: str`, `parents_path: str | None`, `counts: Annotated[dict[str, int], merge_counts]`, `errors: Annotated[list[dict], operator.add]` where each error is `{"stage": str, "message": str}`.
  - `state.merge_counts(a: dict | None, b: dict | None) -> dict` — `{**(a or {}), **(b or {})}`.
  - `nodes.plan(state) -> dict` — adds an error with stage `"plan"` when a requested `ingest`/`crawl` stage has no paths/seeds/sitemaps configured.
  - `nodes.route_after_plan(state) -> list[str] | str` — `["ingest_files"]` if `"ingest"` in stages and paths set, plus `"crawl_web"` if `"crawl"` in stages and seeds or sitemaps set; if neither: `chunk_node_name(strategy)` when `"chunk"` in stages, else `END`.
  - `nodes.ingest_files_node(state) -> dict` — runs `ingest_files`, writes `documents.files.jsonl`, returns path, `counts["files_documents"]`, errors (stage `"ingest"`).
  - `nodes.crawl_web_node(state) -> dict` — runs `WebCrawlerLoader(...).acrawl()` via `asyncio.run`, writes `documents.web.jsonl`, returns path, `counts["web_documents"]`, errors (stage `"crawl"`).
  - `nodes.merge_dedupe(state) -> dict` — reads whichever of `documents.files.jsonl` / `documents.web.jsonl` exist in `output_dir` (from this or earlier runs), dedupes by `content_hash` (first wins, files before web), writes `documents.jsonl`, returns `documents_path`, `counts["documents"]`.
  - `nodes.route_to_chunker(state) -> str` — `chunk_node_name(strategy)` if `"chunk"` in stages else `END`.
  - `nodes.chunk_node_name(strategy: str) -> str` — `f"chunk_{strategy}"`.
  - `nodes.make_chunk_node(strategy: str) -> Callable[[PipelineState], dict]` — calls `run_chunking(output_dir/"documents.jsonl", output_dir, cfg.chunking)` (looking up `CHUNKERS` at call time), returns paths and `counts["chunks"]`, `counts["parents"]`.
  - `nodes.validate(state) -> dict` — `validate_chunks(...)` errors as stage `"validate"`.
  - `builder.build_ingestion_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph` — nodes `plan`, `ingest_files`, `crawl_web` (with `RetryPolicy(max_attempts=3)`; use the `add_node` keyword the installed langgraph version accepts: `retry_policy=` in current releases, `retry=` in older), `merge_dedupe`, one `chunk_<name>` node per `CHUNKERS` key, `validate`. Edges: `START→plan`; conditional `plan` via `route_after_plan` (path map listing all targets); `ingest_files→merge_dedupe`; `crawl_web→merge_dedupe`; conditional `merge_dedupe` via `route_to_chunker`; each `chunk_*→validate`; `validate→END`.
  - `builder.run_pipeline(config: Config, stages: list[str], run_id: str | None = None, resume: bool = False) -> dict` — opens `SqliteSaver.from_conn_string(str(output_dir/"checkpoints.sqlite"))` (context manager), `thread_id = run_id or uuid4().hex`; `resume=True` invokes with `None` input on that thread; returns final state plus `"run_id"`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_graph.py
import pytest
from langchain_core.documents import Document
from ragpipe.config import Config
from ragpipe.graph.builder import build_ingestion_graph, run_pipeline
from ragpipe.graph import nodes
from ragpipe.chunking import strategies
from ragpipe.crawling.web_loader import CrawlResult
from ragpipe.io import read_jsonl

def make_cfg(tmp_path, corpus=None, seeds=(), strategy="recursive"):
    return Config.model_validate({
        "ingestion": {"paths": [str(corpus)] if corpus else []},
        "crawling": {"seeds": list(seeds)},
        "chunking": {"strategy": strategy},
        "output_dir": str(tmp_path / "data")})

@pytest.fixture
def fake_crawler(monkeypatch):
    class Fake:
        def __init__(self, cfg): pass
        async def acrawl(self):
            return CrawlResult([Document(page_content="Web page text about chunking. " * 5,
                                         metadata={"source": "https://e.com/", "source_type": "web",
                                                   "doc_id": "w1", "content_hash": "h", "title": "Home"})],
                               ["https://e.com/x: 404"])
    monkeypatch.setattr(nodes, "WebCrawlerLoader", Fake)

def test_topology():
    m = build_ingestion_graph().get_graph().draw_mermaid()
    for n in ["plan", "ingest_files", "crawl_web", "merge_dedupe", "chunk_recursive", "chunk_small_to_big", "validate"]:
        assert n in m

def test_files_only_recursive(tmp_path, corpus):
    out = run_pipeline(make_cfg(tmp_path, corpus), ["ingest", "crawl", "chunk"])
    assert out["counts"]["documents"] > 0 and out["counts"]["chunks"] > 0
    assert out.get("web_docs_path") is None and out.get("parents_path") is None
    assert any(e["stage"] == "plan" for e in out["errors"])  # crawl requested, nothing configured

def test_both_sources_merge_and_errors(tmp_path, corpus, fake_crawler):
    out = run_pipeline(make_cfg(tmp_path, corpus, seeds=["https://e.com/"]), ["ingest", "crawl", "chunk"])
    types = {d.metadata["source_type"] for d in read_jsonl(tmp_path / "data" / "documents.jsonl")}
    assert {"web", "md"} <= types
    stages = {e["stage"] for e in out["errors"]}
    assert {"ingest", "crawl"} <= stages  # broken.pdf + crawler 404, from parallel branches

def test_routes_to_small_to_big(tmp_path, corpus):
    out = run_pipeline(make_cfg(tmp_path, corpus, strategy="small_to_big"), ["ingest", "chunk"])
    assert out["counts"]["parents"] > 0 and (tmp_path / "data" / "parents.jsonl").exists()
    assert not [e for e in out["errors"] if e["stage"] == "validate"]

def test_chunk_only_reuses_documents(tmp_path, corpus, monkeypatch):
    run_pipeline(make_cfg(tmp_path, corpus), ["ingest"])
    monkeypatch.setattr(nodes, "ingest_files", lambda cfg: pytest.fail("re-ingested"))
    out = run_pipeline(make_cfg(tmp_path, corpus, strategy="small_to_big"), ["chunk"])
    assert out["counts"]["parents"] > 0

def test_resume_after_failure(tmp_path, corpus, monkeypatch):
    calls = {"ingest": 0}
    real_ingest = nodes.ingest_files
    def counting(cfg):
        calls["ingest"] += 1; return real_ingest(cfg)
    monkeypatch.setattr(nodes, "ingest_files", counting)
    real = strategies.CHUNKERS["recursive"]
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", lambda d, c: (_ for _ in ()).throw(RuntimeError("boom")))
    cfg = make_cfg(tmp_path, corpus)
    with pytest.raises(RuntimeError, match="boom"):
        run_pipeline(cfg, ["ingest", "chunk"], run_id="r1")
    monkeypatch.setitem(strategies.CHUNKERS, "recursive", real)
    out = run_pipeline(cfg, ["ingest", "chunk"], run_id="r1", resume=True)
    assert out["counts"]["chunks"] > 0 and calls["ingest"] == 1
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_graph.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.graph`.

- [ ] **Step 3: Implement `state.py`, `nodes.py`, `builder.py`** per the Interfaces block. Nodes import `ingest_files` and `WebCrawlerLoader` as module attributes (`from ragpipe.ingestion.pipeline import ingest_files`) so tests can monkeypatch `nodes.<name>`; nodes rebuild `Config` from `state["config"]` with `Config.model_validate`.

- [ ] **Step 4: Run to verify pass**

Run: `.venv/bin/pytest tests/test_graph.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/ragpipe/graph tests/test_graph.py
git commit -m "feat: LangGraph ingestion graph with parallel sources and checkpoints"
```

---

### Task 9: CLI, example configs, README

**Files:**
- Create: `src/ragpipe/cli.py`, `configs/simple.yaml`, `configs/small_to_big.yaml`, `corpus/.gitkeep`, `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `load_config` (Task 1), `run_pipeline` (Task 8).
- Produces: `cli.app: typer.Typer` with commands, each taking `--config/-c PATH` (required) and repeatable `--set KEY=VALUE`:
  - `ingest` → stages `["ingest"]`; `crawl` → `["crawl"]`; `chunk [--strategy NAME]` → `["chunk"]`; `run [--strategy NAME] [--resume RUN_ID]` → `["ingest","crawl","chunk"]`.
  - Output: one line per count (`documents: N`, `chunks: N`, …), output file paths, `run_id: …`, then errors grouped by stage.
  - All output (including errors) goes to stdout via `typer.echo`, so `CliRunner` sees it.
  - Exit codes: `0` success (ingest/crawl/plan errors are warnings); `1` if any `validate` error; `2` for config `ValidationError` or `FileNotFoundError` (message printed, no traceback).
- `configs/simple.yaml`: ingestion `paths: [./corpus]`, crawling seeds empty, chunking `recursive`, `length_fn: chars`, `chunk_size: 800`, `chunk_overlap: 100`. `configs/small_to_big.yaml`: same sources, `small_to_big`, `length_fn: tokens`, `parent_chunk_size: 1024, parent_overlap: 0, child_chunk_size: 256, child_overlap: 32`, plus a commented-out crawling example (`seeds`, `max_depth: 2`, `max_pages: 200`, `concurrency: 5`, `delay_s: 0.5`).
- `README.md`: setup (venv, `pip install -e '.[dev,tokens]'`), the four commands, where outputs go, how to switch strategy, `--resume`, sitemap `.gz` not supported.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cli.py
from typer.testing import CliRunner
from ragpipe.cli import app
from ragpipe.io import read_jsonl

runner = CliRunner()

def cfg_file(tmp_path, corpus, strategy="recursive"):
    p = tmp_path / "c.yaml"
    p.write_text(f"ingestion: {{paths: ['{corpus}']}}\nchunking: {{strategy: {strategy}}}\noutput_dir: '{tmp_path / 'data'}'\n")
    return p

def test_run_with_broken_file_exits_zero(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 0, r.output
    assert "chunks:" in r.output and "broken.pdf" in r.output and "run_id:" in r.output

def test_chunk_switch_strategy(tmp_path, corpus):
    c = str(cfg_file(tmp_path, corpus))
    runner.invoke(app, ["ingest", "-c", c])
    r = runner.invoke(app, ["chunk", "-c", c, "--strategy", "small_to_big"])
    assert r.exit_code == 0, r.output
    assert (tmp_path / "data" / "parents.jsonl").exists()

def test_set_override(tmp_path, corpus):
    r = runner.invoke(app, ["run", "-c", str(cfg_file(tmp_path, corpus)), "--set", "chunking.params.chunk_size=120",
                            "--set", "chunking.params.chunk_overlap=10"])
    assert r.exit_code == 0, r.output
    assert max(len(d.page_content) for d in read_jsonl(tmp_path / "data" / "chunks.jsonl")) <= 120

def test_cli_bad_strategy(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus)), "--strategy", "nope"])
    assert r.exit_code == 2 and "strategy" in r.output

def test_chunk_without_documents(tmp_path, corpus):
    r = runner.invoke(app, ["chunk", "-c", str(cfg_file(tmp_path, corpus))])
    assert r.exit_code == 2 and "ragpipe ingest" in r.output and "Traceback" not in r.output
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: ragpipe.cli`.

- [ ] **Step 3: Implement `cli.py`, configs, README** per the Interfaces block.

- [ ] **Step 4: Run the full suite**

Run: `.venv/bin/pytest -v`
Expected: all tests pass; only `network`-marked tests deselected.

- [ ] **Step 5: Manual end-to-end check**

Put one file of each type in `corpus/`, then:
Run: `.venv/bin/ragpipe run -c configs/simple.yaml`
Expected: exit 0; `data/documents.jsonl` and `data/chunks.jsonl` exist; chunk count printed.
Run: `.venv/bin/ragpipe chunk -c configs/small_to_big.yaml`
Expected: exit 0 without re-reading files (no ingest counts printed); `data/parents.jsonl` exists; no `validate` errors.
Optional (network): add a small docs site to `crawling.seeds` with `max_pages: 20` and run `ragpipe crawl`; confirm `data/documents.web.jsonl` has readable page text.

- [ ] **Step 6: Commit**

```bash
git add src/ragpipe/cli.py configs corpus/.gitkeep README.md tests/test_cli.py
git commit -m "feat: ragpipe CLI, example configs and README"
```
