# ragpipe

RAG pipeline, phase 1: ingest local files and crawled web pages, then chunk them with a
strategy you choose. LangChain does the work inside each stage; LangGraph runs the stages
(files and web in parallel, then the chosen chunker, then validation) and checkpoints each
run so a failed run can be resumed.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,tokens]'   # 'tokens' is needed for length_fn: tokens
```

## Use

Put PDF, DOCX, Markdown, TXT or HTML files in `corpus/`, then:

```bash
.venv/bin/ragpipe run   -c configs/simple.yaml          # ingest + crawl + chunk
.venv/bin/ragpipe ingest -c configs/simple.yaml         # files only
.venv/bin/ragpipe crawl  -c configs/simple.yaml         # web only (set crawling.seeds or sitemaps)
.venv/bin/ragpipe chunk  -c configs/small_to_big.yaml   # re-chunk without re-reading sources
```

Options:

- `--strategy recursive|small_to_big` switches strategy (params reset to that strategy's defaults).
- `--set chunking.params.chunk_size=500` overrides any config value (repeatable).
- `--resume <run_id>` continues a failed `run` from the last finished step.

## Outputs (`data/`)

| File | Contents |
|---|---|
| `documents.files.jsonl`, `documents.web.jsonl` | cleaned documents per source |
| `documents.jsonl` | merged, de-duplicated documents |
| `chunks.jsonl` | chunks to embed (children for small_to_big) |
| `parents.jsonl` | small_to_big parents, linked by `parent_id` |
| `checkpoints.sqlite` | LangGraph run checkpoints |

Exit codes: `0` ok (problems with single files or pages are printed as warnings), `1` chunk
validation failed or a whole source produced nothing (its previous output is kept),
`2` bad config or nothing to chunk yet.

## Chunking strategies

- `recursive` (simple): `RecursiveCharacterTextSplitter`; `chunk_size`, `chunk_overlap`,
  optional `separators` (a list, or `markdown`).
- `small_to_big` (advanced): documents split into parents, parents split into children;
  search the children, hand the parent to the LLM.

## Crawler notes

Static HTML only (no JavaScript rendering). Respects robots.txt, stays inside
`allowed_domains` (defaults to the seed/sitemap hosts), waits `delay_s` between requests
to a host, retries 5xx errors. Sitemaps must be plain XML (`.gz` is not supported).

## Tests

```bash
.venv/bin/pytest            # offline suite
.venv/bin/pytest -m network # tests that download the tokenizer
```
