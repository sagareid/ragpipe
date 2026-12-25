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

## Tracing with Langfuse (optional)

Command-line runs can be traced in [Langfuse](https://langfuse.com), one step per graph node.

1. Create a free project at <https://cloud.langfuse.com>.
2. Add its three variables to `.env` (gitignored) in the folder you run `ragpipe` from, or
   export them. Exported variables win over `.env`.

   ```
   LANGFUSE_PUBLIC_KEY=...
   LANGFUSE_SECRET_KEY=...
   LANGFUSE_BASE_URL=...   # the region URL shown with the keys
   ```

3. Install the extra and add the block to your config:

   ```bash
   .venv/bin/pip install -e '.[observability]'
   ```

   ```yaml
   observability:
     environment: development   # default
     capture_content: true      # default
   ```

**What is sent:** each step's inputs and outputs (config, file paths, counts, warnings, and
for model calls the question, retrieved text and answer), the `run_id`, the model, token
counts, timings, scores and error messages. With `capture_content: false`, text in inputs,
outputs, step metadata and error messages is replaced by `[masked]`; use this before
indexing private documents. The values of `LANGFUSE_SECRET_KEY`, `PINECONE_API_KEY` and
`GOOGLE_API_KEY` are removed from traces either way.

Tracing never fails a run: with missing keys or Langfuse unreachable you get one warning.
Agent calls (below) are never traced. Without the block, `langfuse` is not loaded.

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

## Agent (A2A): let other agents call the pipeline

The pipeline is also an agent, `ingestion_agent`. A calling agent fills in the same YAML
config you would put in a file and sends it as the text of its message; the agent runs
the pipeline (no LLM involved) and replies with JSON.

Payload (YAML or JSON; a ```` ```yaml ```` fence is fine):

```yaml
ingestion: {paths: [./corpus/legalbenchrag/data/corpus/privacy_qa]}
chunking: {strategy: small_to_big, length_fn: tokens}
output_dir: ./data/legalbench
stages: [ingest, chunk]   # optional, default: ingest, crawl, chunk
resume: <run_id>          # optional: continue a failed run
```

Reply:

```json
{"status": "ok | failed | error", "run_id": "...", "counts": {"documents": 101, "chunks": 1224, "parents": 278},
 "paths": {"documents": "...", "chunks": "...", "parents": "..."}, "errors": [{"stage": "...", "message": "..."}], "message": "..."}
```

`failed` means the pipeline ran but a source produced nothing or chunk validation failed;
`error` means the request was rejected (bad YAML/config, forbidden path, unknown `resume`).

**Limits for agent callers**, because other agents choose the config:

- `ingestion.paths` must be inside `RAGPIPE_ALLOWED_ROOTS` (default `./corpus`; several roots
  separated by `:`). Symlinks that lead outside a folder are skipped.
- `output_dir` must be a subfolder of `RAGPIPE_DATA_ROOT` (default `./data`), e.g. `./data/my-run`.
  Two calls on the same `output_dir` at once: the second gets `error: ... busy`.
- Crawling is off for agents until you set `RAGPIPE_ALLOWED_HOSTS` (e.g. `docs.example.com,example.org`);
  seeds, sitemaps and `allowed_domains` must be within those hosts, and `respect_robots` stays on.
- `resume` re-checks the stored run's config against the same limits. A run_id works like a
  password for that run: share it only with the agent that should continue it.

**Call it in-process (Python):**

```python
from langchain_core.messages import HumanMessage
from ragpipe.agent.graph import graph
out = graph.invoke({"messages": [HumanMessage(content=open("configs/legalbench.yaml").read())]})
print(out["messages"][-1].content)
```

**Call it over A2A** (LangGraph Agent Server):

```bash
.venv/bin/langgraph dev --no-browser          # serves http://127.0.0.1:2024
.venv/bin/python examples/call_ingestion_agent.py configs/legalbench.yaml
```

- Endpoint: `POST http://127.0.0.1:2024/a2a/<assistant_uuid>` (JSON-RPC `message/send`). The server
  creates one assistant per graph; A2A needs its UUID, which `call_agent` looks up for you from
  the graph name (`POST /assistants/search` with `{"graph_id": "ingestion_agent"}`).
- Agent card: `GET http://127.0.0.1:2024/.well-known/agent-card.json?assistant_id=<assistant_uuid>`.
- From your own agent: `ragpipe.agent.client.call_agent(build_payload(config_dict))`.
- A2A `contextId` must be a UUID (omit it on the first call).
- To turn A2A off, add `"http": {"disable_a2a": true}` to `langgraph.json`.
