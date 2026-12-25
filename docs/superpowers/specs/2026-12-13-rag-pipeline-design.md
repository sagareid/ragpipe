# RAG Pipeline — Phase 1: Ingestion, Web Crawling, Chunking (LangChain + LangGraph)

## Context
`/home/seidn/lab` is an empty git repo (no commits). We're starting a RAG pipeline in Python 3.12 using **LangChain for the components** (loaders, splitters, Documents) and **LangGraph for orchestration** (the pipeline is a graph of stage nodes), building the first three stages: **ingestion** (files → documents), **web crawling** (URLs → documents, same flow), and **chunking** with user-selected strategies from simple (recursive) to advanced (small-to-big). Embedding, vector store, retrieval and generation will be planned separately; this phase leaves clean seams for them.

Decisions: LangChain components + LangGraph orchestration; sources = PDF, MD/TXT, DOCX, HTML files, and web; crawler = static HTML + sitemap (no JS rendering); users pick strategies via YAML config with CLI overrides.

## Design principles
- **LangChain `Document` everywhere** (`langchain_core.documents.Document`): every stage takes and returns lists of `Document`, so later stages (embeddings, vector stores, `ParentDocumentRetriever`) plug in directly.
- **Stages are decoupled by files on disk.** Each stage writes JSONL (`page_content` + `metadata`) to `data/`, so you can re-chunk with a new strategy without re-crawling or re-parsing.
- **Thin registry** maps config names → LangChain loaders/splitters. Adding a strategy = one factory function + `@register("name")`.
- **Split of responsibility:** LangChain does the work inside a stage; LangGraph decides which stages run, in what order, retries them, and checkpoints progress. Stage functions stay plain Python so they're unit-testable without the graph.

## Orchestration — LangGraph ingestion graph (`graph/`)
```
START ─► plan ─┬─► ingest_files ─┐
               └─► crawl_web ────┴─► merge_dedupe ─► route_strategy ─┬─► chunk_recursive ──┐
                                                                    └─► chunk_small_to_big ┴─► validate ─► END
```
- **State** (`TypedDict`): `config`, `run_id`, `sources_to_run` (files/web), artifact paths (`documents_path`, `chunks_path`, `parents_path`), counts, and `errors: Annotated[list, operator.add]` (reducer so parallel nodes can both append). Documents live in JSONL, not in state, so state stays small and checkpoints stay cheap.
- **`plan`**: reads config, decides which source branches run; conditional edge fans out to `ingest_files` and/or `crawl_web` (run in parallel when both are configured; `Send`/multi-edge).
- **`merge_dedupe`**: fan-in; merges both branches' outputs into `documents.jsonl` by `content_hash`.
- **`route_strategy`**: conditional edge on `config.chunking.strategy` → the matching chunk node. New strategies = new node + registry entry + route entry.
- **`validate`**: checks chunk invariants (sizes, `parent_id` resolution), records stats; failures go to `errors`.
- **Reliability:** `RetryPolicy` on `crawl_web` (network) nodes; `SqliteSaver` checkpointer keyed by `run_id` so a failed run resumes from the last finished node (e.g. re-chunk without re-crawling).
- **Entry points:** `ragpipe run` invokes the full graph; `ragpipe ingest|crawl|chunk` invoke the graph with `sources_to_run`/start node narrowed, so single-stage runs use the same code path.
- Later phases add nodes to the same graph (`embed`, `index`) and a separate **query graph** (retrieve → expand parents → rerank → generate), which is where LangGraph pays off most.

## Project layout
```
lab/
  pyproject.toml            # deps, `ragpipe` CLI entry point
  configs/
    simple.yaml             # recursive chunking
    small_to_big.yaml       # hierarchical chunking
  src/ragpipe/
    config.py               # pydantic config schema + YAML load + CLI --set overrides
    registry.py             # name → factory registry (loaders, chunkers; later embedders/stores)
    io.py                   # Document <-> JSONL, content hashing, stable IDs
    cli.py                  # typer: ingest | crawl | chunk | run  (all invoke the graph)
    graph/
      state.py              # PipelineState TypedDict + reducers
      nodes.py              # plan, ingest_files, crawl_web, merge_dedupe, chunk_*, validate
      builder.py            # build_ingestion_graph(checkpointer) -> compiled StateGraph
    ingestion/
      loaders.py            # extension → LangChain loader mapping
      cleaning.py           # whitespace/unicode normalization
      pipeline.py           # walk paths, load, clean, dedupe, write documents.jsonl
    crawling/
      web_loader.py         # WebCrawlerLoader(BaseLoader): async crawl, lazy_load() yields Documents
      robots.py             # robots.txt checks (protego)
      sitemap.py            # sitemap.xml / sitemap index parsing
    chunking/
      strategies.py         # recursive + small_to_big factories (registered)
      small_to_big.py       # parent/child splitting with parent_id linkage
      pipeline.py           # documents.jsonl -> chunks.jsonl (+ parents.jsonl)
  tests/                    # pytest, small fixtures (sample.pdf, .docx, .html, .md)
  data/                     # gitignored
```

## Document metadata contract
- Source docs: `doc_id` (hash of source+content), `source` (path/URL), `source_type`, `title`, `content_hash`, plus loader metadata (e.g. `page` from PyPDFLoader).
- Chunks: inherit doc metadata + `chunk_id`, `chunk_index`, `start_index` (from `add_start_index=True`), `strategy`, and for small-to-big `level` (`parent`/`child`) and `parent_id`.

## Stage 1 — Ingestion (LangChain loaders)
| Ext | Loader |
|---|---|
| `.pdf` | `PyPDFLoader` (one Document per page, `page` metadata) |
| `.docx` | `Docx2txtLoader` |
| `.md`, `.txt` | `TextLoader` (autodetect encoding) |
| `.html`, `.htm` | `BSHTMLLoader` |

`pipeline.py`: walk configured paths/globs → pick loader by extension → `lazy_load()` → clean → assign `doc_id`/`content_hash` → skip hashes already in `documents.jsonl` (incremental re-runs) → append. Per-file errors are logged and skipped; summary printed at the end.

## Stage 2 — Web crawling
LangChain's `RecursiveUrlLoader`/`SitemapLoader` don't honor robots.txt or give per-host rate limiting, so we write one custom **`WebCrawlerLoader(BaseLoader)`** — still a standard LangChain loader (`load()`/`lazy_load()`), usable anywhere LangChain expects one.
- `httpx.AsyncClient`: concurrency limit, per-host delay, timeout, retries, generic User-Agent.
- Inputs: seed URLs and/or sitemap URLs. Limits: `max_depth`, `max_pages`, `allowed_domains`, include/exclude regexes. URL normalization + seen-set; robots.txt via `protego`.
- Main-content extraction with `trafilatura` (strips nav/footers) → `Document(source_type="web", url, title, fetched_at)`.
- Output goes through the same cleaning/dedupe/write path as Stage 1.

## Stage 3 — Chunking (user-selected, simple → advanced)
**Level 1 — `recursive`**: `RecursiveCharacterTextSplitter`
- Params: `chunk_size`, `chunk_overlap`, `separators` (optional), `length_fn: chars | tokens`. Tokens uses `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)`. Markdown files can use `RecursiveCharacterTextSplitter.from_language(Language.MARKDOWN)` via `separators: markdown`.
- `add_start_index=True` for exact offsets.

**Level 2 — `small_to_big`** (parent-document)
- Params: `parent_chunk_size`, `parent_overlap`, `child_chunk_size`, `child_overlap`, `length_fn`.
- Two `RecursiveCharacterTextSplitter`s: doc → parents (each gets `parent_id`) → each parent → children (metadata `parent_id`).
- Writes children to `chunks.jsonl` (to be embedded) and parents to `parents.jsonl` (returned at retrieval time). This is the same data shape LangChain's `ParentDocumentRetriever`/`MultiVectorRetriever` use (`id_key="parent_id"` + a docstore), so the retrieval phase can load `parents.jsonl` into an `InMemoryStore`/`LocalFileStore` and children into any vector store without re-chunking.

Future strategies (registry slots, not built now): `MarkdownHeaderTextSplitter` structure-aware, sentence-window, `SemanticChunker` (langchain_experimental, needs embeddings).

## Config + CLI
```yaml
# configs/small_to_big.yaml
ingestion:  { paths: ["./docs"], include: ["*.pdf","*.md","*.txt","*.docx","*.html"] }
crawling:   { seeds: ["https://example.com/docs"], sitemaps: [], max_depth: 2, max_pages: 200,
              allowed_domains: ["example.com"], concurrency: 5, delay_s: 0.5 }
chunking:
  strategy: small_to_big          # or: recursive
  length_fn: tokens
  params: { parent_chunk_size: 1024, parent_overlap: 0, child_chunk_size: 256, child_overlap: 32 }
output_dir: ./data
```
CLI (typer): `ragpipe ingest -c cfg.yaml`, `ragpipe crawl -c cfg.yaml`, `ragpipe chunk -c cfg.yaml --strategy recursive --set chunking.params.chunk_size=800`, `ragpipe run -c cfg.yaml`. Pydantic validates config, so a bad strategy name or missing param fails fast with a clear message.

## Dependencies
`langgraph`, `langgraph-checkpoint-sqlite`, `langchain-core`, `langchain-community` (loaders), `langchain-text-splitters`, `pypdf`, `docx2txt`, `beautifulsoup4`, `httpx`, `trafilatura`, `protego`, `pydantic`, `pyyaml`, `typer`, `tiktoken`; dev: `pytest`, `pytest-asyncio`, `respx`. `pyproject.toml` + `python -m venv` (uv isn't installed).

## Build order
1. Skeleton: pyproject, config, registry, io (JSONL), CLI stub.
2. Ingestion loaders + pipeline + tests.
3. Recursive chunking + chunk pipeline + tests.
4. Small-to-big + tests.
5. `WebCrawlerLoader` + tests with mocked HTTP.
6. LangGraph state, nodes, builder; wire CLI commands to the graph.
7. `run` command end-to-end.

## Verification
- `pytest`: each loader on fixture files; recursive invariants (no chunk over size, `start_index` maps back to source text); small-to-big invariants (each child's text occurs in its parent, every `parent_id` resolves in `parents.jsonl`); crawler via `respx` (depth/domain limits, robots disallow, sitemap parsing, dedupe).
- Graph tests: routing (files-only, web-only, both in parallel; each strategy routes to its node), `errors` reducer collects from both branches, resume from checkpoint after a forced failure in `chunk_*` skips re-ingestion. `graph.get_graph().draw_mermaid()` printed to confirm topology.
- Manual end-to-end: `ragpipe run -c configs/simple.yaml` on a folder with one file of each type plus a small real site; inspect `data/chunks.jsonl`; then switch to `configs/small_to_big.yaml` and re-run only `ragpipe chunk` to confirm stages are independent.

# Phase 2 — Embedding + Pinecone + user-started incremental updates (planned, not built)

Goal: $0 cost while learning (user has a Pinecone free account + API key; no OpenAI key; machine: 16 cores, ~7.6 GB RAM in WSL, NVIDIA GeForce MX570 A with 2 GB VRAM, usable from WSL via CUDA).

- **Embeddings:** `Qwen3-Embedding-0.6B` via `langchain-huggingface` `HuggingFaceEmbeddings` (sentence-transformers). Config `device: auto` → CUDA in fp16 (~1.2 GB weights) with small batches (8–16) and `max_seq_length` 512 to fit 2 GB VRAM; automatic fallback to CPU on OOM or no CUDA. Fallback model if VRAM is too tight: `google/embeddinggemma-300m` (768 dims → separate index). 1024 dims. Model name + dims recorded in config and index metadata; changing model = new index + full re-embed.
- **Vector store:** Pinecone serverless via `langchain-pinecone` `PineconeVectorStore`. Index created by code if missing: `dimension=1024`, `metric=cosine`. **One namespace per chunking strategy** (`recursive`, `small_to_big`) so strategies can be compared side by side.
- **Small-to-big parents:** parent text stored in each child's Pinecone metadata (`parent_text`, under the 40 KB/vector metadata limit for ~1K-token parents) → no separate docstore, stays stateless. Retrieval expands child → parent by reading that field.
- **Incremental updates:** LangChain Indexing API `index(docs, record_manager, vector_store, cleanup="incremental", source_id_key="source")` with `SQLRecordManager` on local SQLite (`data/record_manager.db`). Unchanged chunks skipped; changed/removed sources' stale vectors deleted. Crawler sends ETag/If-Modified-Since to skip unchanged pages.
- **Graph:** new node `embed_index` after `validate`; retry policy for Pinecone network errors.
- **Updates:** started by the user, from the demo page or with `ragpipe run`; nothing runs on a schedule. The demo page warns from day 5, because a free index is archived after 7 days of inactivity. Later option: GitHub Actions cron, with the record-manager SQLite persisted (Actions cache or a free Postgres).
- **Secrets:** `PINECONE_API_KEY` in `.env` (gitignored), loaded with `python-dotenv`; GitHub Secrets later. Never logged or committed.
- **Config additions:** `embedding: {provider: huggingface, model: Qwen/Qwen3-Embedding-0.6B, batch_size: 32}`, `vector_store: {provider: pinecone, index: ragpipe, namespace_from_strategy: true}`; local `chroma` provider kept as offline fallback.
- **Verification:** first run embeds everything; immediate re-run reports ~0 added/0 deleted; edit one file → only its chunks re-embedded and old ones deleted; Pinecone console shows vectors in both namespaces.

# Phase 3 (partial) — Answer generation with Gemini (planned, not built)

Decision: **Gemini only**, paid from the user's Google AI Pro monthly Cloud credits (~$10/mo reported; claimed in Google AI Studio after joining the Google Developer Program + $5 Gemini API prepayment).

- **Library:** `langchain-google-genai` `ChatGoogleGenerativeAI` inside the LangGraph `generate` node (keeps the LangChain-everywhere design; prompt via `ChatPromptTemplate`).
- **Model:** configurable `llm.model`; pick a current Flash-class model from the AI Studio model list at build time (cheap, fast, plenty for grounded Q&A). Pro-class model available via config for comparison.
- **Grounding + citations:** retrieved parent chunks numbered `[1]..[k]` in the prompt with their source path/URL; system prompt: answer only from these sources, cite as `[n]`, say "not in the sources" otherwise. Output parsed (structured output: `answer` + `cited_ids`) and cited ids validated against what was sent; citations mapped back to `source` + `start_index`.
- **Settings:** low temperature, `max_output_tokens` cap, streaming for CLI output.
- **Robustness:** retries/backoff on 429/5xx (free/low tiers are rate-limited); handle blocked/empty responses (safety finish reasons) with a clear message instead of crashing.
- **Cost controls:** top-k parents capped (e.g. 5, ~1K tokens each → ~6K input tokens/question); log token usage per call to `data/usage.jsonl`; optional daily request cap in config to stay inside the monthly credits.
- **Auth:** `GOOGLE_API_KEY` created in Google AI Studio, stored in `.env` (gitignored); GitHub Secret later. Make sure the key's project is the one with billing/credits attached.

## Next to plan
Retrieval (dense + parent expansion, metadata filters), reranking, query graph wiring (retrieve → expand → generate), evaluation.
