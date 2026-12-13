# Phase 1 as an A2A-callable Ingestion Agent — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the phase 1 pipeline as an agent that other agents call — from Python or over the A2A protocol via LangGraph's Agent Server — with the caller sending the YAML config as the message payload.

**Architecture:** A new LangGraph graph `ingestion_agent` with a `messages` state (A2A requires it). Its single node reads the last user message, parses it as a YAML request (the phase 1 `Config` plus `stages` / `resume`), checks paths against allowed roots, runs the existing `run_pipeline`, and replies with one assistant message whose text is a JSON result. `langgraph.json` registers the graph so `langgraph dev` serves it at `/a2a/ingestion_agent`; a small client module builds the payload and calls the endpoint. No LLM in the callee: the caller decides the config, the agent executes it deterministically.

**Tech Stack:** existing phase 1 stack; `langgraph-cli[inmem]` (dev, for `langgraph dev`); `httpx` for the A2A client; tests: pytest, respx.

**Spec:** this conversation's decisions (2026-12-13), recorded here: caller populates the YAML config as the call payload; callable both from Python and through LangGraph server (A2A). A2A facts from https://docs.langchain.com/langsmith/server-a2a: state must have `messages`; text parts map into `messages`; no general DataPart mapping; endpoint `POST /a2a/{assistant_id}` JSON-RPC `message/send`; `contextId` must be a UUID; agent card at `/.well-known/agent-card.json?assistant_id=...`; `langgraph-api >= 0.4.21`; disable with `"http": {"disable_a2a": true}`.

## Global Constraints

- Phase 1 behaviour is unchanged: `ragpipe` CLI, `run_pipeline`, config schema and outputs stay as they are.
- Payload = UTF-8 text of the last user message: YAML (JSON is valid YAML) mapping with the `Config` keys (`ingestion`, `crawling`, `chunking`, `output_dir`) plus optional `stages` (subset of `ingest`, `crawl`, `chunk`; default all three) and `resume` (a run_id). A ```` ```yaml ```` fence around it is allowed. Unknown keys are rejected (same `extra="forbid"` rules as phase 1).
- Path safety (the server runs on this machine and takes paths from other agents): every `ingestion.paths` entry must resolve inside one of `RAGPIPE_ALLOWED_ROOTS` (os.pathsep-separated env var; default `./corpus`), and `output_dir` inside `RAGPIPE_DATA_ROOT` (default `./data`). Violations are rejected before any work.
- Reply = one assistant message whose content is a JSON object: `{"status": "ok"|"failed"|"error", "run_id", "counts", "paths": {"documents", "chunks", "parents"}, "errors": [{"stage","message"}], "message"}`. `failed` = pipeline ran but a stage in `FAILING_STAGES` (`validate`, `ingest_failed`, `crawl_failed`) reported errors; `error` = request rejected or pipeline raised (no traceback in the reply).
- No API keys, no LLM calls, no paid services. `langgraph dev` binds to localhost only.
- Commit messages must not mention Claude.

## Review Focus

1. **Payload arrives as content blocks, not a string** (A2A maps parts to LangChain content blocks) → text blocks are joined and parsed. (Task 1: `test_text_from_content_blocks`.)
2. **Caller sends paths outside the corpus or `..` tricks / absolute `/etc`** → rejected with `status: error` naming the path; nothing runs. (Task 1: `test_path_outside_allowed_roots`, `test_output_dir_outside_data_root`.)
3. **Malformed YAML, a non-mapping payload, or an empty message** → `status: error` reply, graph does not raise. (Task 1: `test_bad_yaml`, `test_payload_must_be_mapping`; Task 2: `test_agent_error_reply_not_exception`.)
4. **Unknown `resume` id** → `status: error` with "no run". (Task 2: `test_agent_resume_unknown`.)
5. **A2A response shape differs by version** (artifacts vs `status.message`, v0.3 vs v1.0) → client reads text from `result.artifacts[].parts[]` first, then `result.status.message.parts[]`, and also accepts `result.task`. (Task 3: `test_client_reads_status_message_fallback`, `test_client_reads_v1_task_wrapper`.)

---

### Task 1: Request parsing and path safety

**Files:**
- Create: `src/ragpipe/agent/__init__.py`, `src/ragpipe/agent/request.py`
- Modify: `src/ragpipe/cli.py` (import `FAILING_STAGES` from `ragpipe.graph.nodes` instead of defining it)
- Modify: `src/ragpipe/graph/nodes.py` (define `FAILING_STAGES = {"validate", "ingest_failed", "crawl_failed"}`)
- Test: `tests/test_agent_request.py`

**Interfaces:**
- Consumes: `Config` (phase 1 `ragpipe.config`).
- Produces (`ragpipe.agent.request`):
  - `AgentRequest(config: Config, stages: list[str], resume: str | None)` (frozen dataclass)
  - `message_text(content: str | list) -> str` — a string as-is; a list → `"\n".join` of `block["text"]` for dict blocks with `type == "text"` (and plain strings in the list).
  - `parse_request(text: str) -> AgentRequest` — strips one surrounding ```` ``` ```` / ```` ```yaml ```` fence; `yaml.safe_load`; must be a mapping (`ValueError("payload must be a YAML mapping of config keys")`); pops `stages` (validated against `{"ingest","crawl","chunk"}`, default all, `ValueError` naming the bad stage) and `resume` (str or None); `Config.model_validate(rest)` (pydantic `ValidationError` propagates); empty text → `ValueError("empty payload")`.
  - `allowed_roots() -> list[Path]` / `data_root() -> Path` — from `RAGPIPE_ALLOWED_ROOTS` (split on `os.pathsep`) / `RAGPIPE_DATA_ROOT`, defaults `[Path("corpus")]` / `Path("data")`, all `.resolve()`d.
  - `check_paths(config: Config) -> None` — `ValueError(f"ingestion path {p} is outside the allowed roots: ...")` / `ValueError(f"output_dir {d} is outside {data_root}")`; uses `Path.resolve()` + `is_relative_to`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_agent_request.py
import pytest
from pydantic import ValidationError
from ragpipe.agent.request import parse_request, message_text, check_paths

FENCE = "`" * 3
PAYLOAD = FENCE + "yaml\ningestion: {paths: [./corpus/x]}\nchunking: {strategy: small_to_big}\nstages: [ingest, chunk]\n" + FENCE

def test_parse_yaml_payload():
    req = parse_request(PAYLOAD)
    assert req.stages == ["ingest", "chunk"] and req.resume is None
    assert req.config.chunking.strategy == "small_to_big"

def test_json_payload_and_default_stages():
    req = parse_request('{"chunking": {"strategy": "recursive"}, "resume": "abc"}')
    assert req.stages == ["ingest", "crawl", "chunk"] and req.resume == "abc"

def test_text_from_content_blocks():
    blocks = [{"type": "text", "text": "chunking:"}, {"type": "text", "text": "  strategy: recursive"}]
    assert parse_request(message_text(blocks)).config.chunking.strategy == "recursive"

def test_bad_yaml():
    with pytest.raises(ValueError):
        parse_request("chunking: {strategy: [")

def test_payload_must_be_mapping():
    with pytest.raises(ValueError, match="mapping"):
        parse_request("- just\n- a list")

def test_bad_stage():
    with pytest.raises(ValueError, match="embed"):
        parse_request("stages: [ingest, embed]")

def test_unknown_config_key():
    with pytest.raises(ValidationError):
        parse_request("chunking: {stratgy: recursive}")

def test_path_outside_allowed_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path / "corpus"))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    for bad in ["/etc", str(tmp_path / "corpus" / ".." / "secrets")]:
        with pytest.raises(ValueError, match="outside the allowed roots"):
            check_paths(parse_request(f"ingestion: {{paths: ['{bad}']}}\noutput_dir: '{tmp_path / 'data' / 'x'}'").config)

def test_output_dir_outside_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path / "corpus"))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    with pytest.raises(ValueError, match="output_dir"):
        check_paths(parse_request(f"output_dir: '{tmp_path / 'elsewhere'}'").config)

def test_paths_inside_roots_ok(tmp_path, monkeypatch):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(tmp_path / "corpus"))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))
    check_paths(parse_request(f"ingestion: {{paths: ['{tmp_path / 'corpus' / 'a'}']}}\noutput_dir: '{tmp_path / 'data' / 'run1'}'").config)
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/pytest tests/test_agent_request.py -q` → FAIL, `ModuleNotFoundError: ragpipe.agent`.
- [ ] **Step 3: Implement `request.py`; move `FAILING_STAGES` to `graph/nodes.py` and import it in `cli.py`.**
- [ ] **Step 4: Run** — `.venv/bin/pytest -q` → all pass (10 new).
- [ ] **Step 5: Commit** — `git add src/ragpipe/agent src/ragpipe/cli.py src/ragpipe/graph/nodes.py tests/test_agent_request.py && git commit -m "feat: parse agent payloads and enforce allowed paths"`

---

### Task 2: The `ingestion_agent` graph

**Files:**
- Create: `src/ragpipe/agent/graph.py`
- Test: `tests/test_agent_graph.py`

**Interfaces:**
- Consumes: `message_text`, `parse_request`, `check_paths` (Task 1); `run_pipeline` (phase 1); `FAILING_STAGES` (Task 1).
- Produces (`ragpipe.agent.graph`):
  - `AgentState(TypedDict)`: `messages: Annotated[list[AnyMessage], add_messages]`.
  - `handle_request(text: str) -> dict` — the JSON result object (Global Constraints shape); catches `ValidationError`, `ValueError`, `FileNotFoundError`, `yaml.YAMLError` → `status: "error"`, `message: str(exc)` (pydantic errors summarised: field path + message per error).
  - `run_ingestion(state: AgentState) -> dict` — takes the last `HumanMessage` (none → error result), returns `{"messages": [AIMessage(content=json.dumps(result))]}`.
  - `build_agent_graph(checkpointer=None)` — `StateGraph(AgentState)`, node `run_ingestion`, `START → run_ingestion → END`.
  - module-level `graph = build_agent_graph()` (what `langgraph.json` points at; the server supplies persistence).

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_agent_graph.py
import json
from langchain_core.messages import HumanMessage
from ragpipe.agent.graph import graph

def call(text):
    out = graph.invoke({"messages": [HumanMessage(content=text)]})
    return json.loads(out["messages"][-1].content)

def payload(corpus, out, extra=""):
    return f"ingestion: {{paths: ['{corpus}']}}\nchunking: {{strategy: small_to_big}}\noutput_dir: '{out}'\nstages: [ingest, chunk]\n{extra}"

def roots(monkeypatch, tmp_path, corpus):
    monkeypatch.setenv("RAGPIPE_ALLOWED_ROOTS", str(corpus.parent))
    monkeypatch.setenv("RAGPIPE_DATA_ROOT", str(tmp_path / "data"))

def test_agent_runs_pipeline(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus, tmp_path / "data" / "a"))
    assert r["status"] == "ok" and r["counts"]["parents"] > 0 and r["run_id"]
    assert r["paths"]["parents"].endswith("parents.jsonl")
    assert any("broken.pdf" in e["message"] for e in r["errors"])  # warning, still ok

def test_agent_error_reply_not_exception(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    for bad in ["chunking: {strategy: nope}", "", "ingestion: {paths: ['/etc']}"]:
        r = call(bad)
        assert r["status"] == "error" and r["message"]

def test_agent_failed_status(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus / "missing", tmp_path / "data" / "b"))
    assert r["status"] == "failed" and any(e["stage"] == "ingest_failed" for e in r["errors"])

def test_agent_resume_unknown(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    r = call(payload(corpus, tmp_path / "data" / "c", "resume: nope"))
    assert r["status"] == "error" and "no run" in r["message"]

def test_agent_content_blocks(tmp_path, corpus, monkeypatch):
    roots(monkeypatch, tmp_path, corpus)
    text = payload(corpus, tmp_path / "data" / "d")
    out = graph.invoke({"messages": [HumanMessage(content=[{"type": "text", "text": text}])]})
    assert json.loads(out["messages"][-1].content)["status"] == "ok"
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/pytest tests/test_agent_graph.py -q` → FAIL, `ModuleNotFoundError: ragpipe.agent.graph`.
- [ ] **Step 3: Implement `graph.py`.**
- [ ] **Step 4: Run** — `.venv/bin/pytest -q` → all pass.
- [ ] **Step 5: Commit** — `git add src/ragpipe/agent/graph.py tests/test_agent_graph.py && git commit -m "feat: ingestion agent graph with a messages interface"`

---

### Task 3: A2A client for calling agents

**Files:**
- Create: `src/ragpipe/agent/client.py`
- Test: `tests/test_agent_client.py`

**Interfaces:**
- Consumes: `Config` (phase 1).
- Produces (`ragpipe.agent.client`):
  - `build_payload(config: Config | dict, stages: Sequence[str] = ("ingest","crawl","chunk"), resume: str | None = None) -> str` — YAML text (`yaml.safe_dump(..., sort_keys=False)`) of `config` (`Config.model_dump(mode="json")` if a model) plus `stages` and `resume` when given.
  - `call_agent(payload: str, base_url: str = "http://127.0.0.1:2024", assistant_id: str = "ingestion_agent", context_id: str | None = None, timeout_s: float = 3600) -> dict` — POST `{base_url}/a2a/{assistant_id}` JSON-RPC 2.0 `{"jsonrpc":"2.0","id":<uuid4>,"method":"message/send","params":{"message":{"role":"user","parts":[{"kind":"text","text":payload}],"messageId":<uuid4>, "contextId"?}}}`; on JSON-RPC `error` raise `RuntimeError(f"A2A error {code}: {message}")`; result = `body["result"]`, unwrap `result["task"]` if present; reply text = first text part found in `result["artifacts"][*]["parts"]`, else `result["status"]["message"]["parts"]` (parts with `kind == "text"` or a `text` key); return `json.loads(text)`.
  - `agent_card(base_url: str = ..., assistant_id: str = ...) -> dict` — GET `{base_url}/.well-known/agent-card.json?assistant_id={assistant_id}`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_agent_client.py
import json, httpx, respx, yaml
from ragpipe.agent.client import build_payload, call_agent
from ragpipe.config import Config

URL = "http://127.0.0.1:2024/a2a/ingestion_agent"
RESULT = {"status": "ok", "run_id": "r1", "counts": {"chunks": 3}}

def test_build_payload_roundtrip():
    text = build_payload({"chunking": {"strategy": "recursive"}}, stages=["chunk"])
    assert yaml.safe_load(text) == {"chunking": {"strategy": "recursive"}, "stages": ["chunk"]}
    assert "output_dir" in yaml.safe_load(build_payload(Config()))

@respx.mock
def test_client_sends_message_send_and_reads_artifact():
    route = respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "task", "artifacts": [{"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}]}})
    assert call_agent("chunking: {strategy: recursive}") == RESULT
    sent = json.loads(route.calls[0].request.content)
    assert sent["method"] == "message/send"
    assert sent["params"]["message"]["parts"] == [{"kind": "text", "text": "chunking: {strategy: recursive}"}]
    assert "contextId" not in sent["params"]["message"]

@respx.mock
def test_client_reads_status_message_fallback():
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "status": {"message": {"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}}}})
    assert call_agent("x: 1") == RESULT

@respx.mock
def test_client_reads_v1_task_wrapper():
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {"task": {
        "artifacts": [{"parts": [{"text": json.dumps(RESULT)}]}]}}})
    assert call_agent("x: 1") == RESULT

@respx.mock
def test_client_raises_on_jsonrpc_error():
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "error": {"code": -32602, "message": "Invalid thread ID"}})
    try:
        call_agent("x: 1", context_id="not-a-uuid")
    except RuntimeError as exc:
        assert "-32602" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")
```

- [ ] **Step 2: Run to verify failure** — `.venv/bin/pytest tests/test_agent_client.py -q` → FAIL, `ModuleNotFoundError`.
- [ ] **Step 3: Implement `client.py`** (sync `httpx.Client`).
- [ ] **Step 4: Run** — `.venv/bin/pytest -q` → all pass.
- [ ] **Step 5: Commit** — `git add src/ragpipe/agent/client.py tests/test_agent_client.py && git commit -m "feat: A2A client to call the ingestion agent"`

---

### Task 4: Serve with LangGraph (`langgraph.json`), docs, live A2A check

**Files:**
- Create: `langgraph.json`, `examples/call_ingestion_agent.py`
- Modify: `pyproject.toml` (dev extra adds `langgraph-cli[inmem]`), `README.md` (new "Agent (A2A)" section), `.gitignore` (`.langgraph_api/`)

**Interfaces:**
- `langgraph.json`: `{"dependencies": ["."], "graphs": {"ingestion_agent": "./src/ragpipe/agent/graph.py:graph"}}` — no `env` entry: phase 1 needs no keys, and pointing at a missing `.env` would break startup.
- `examples/call_ingestion_agent.py`: builds a payload from `configs/legalbench.yaml` (`yaml.safe_load` → `build_payload(..., stages=["ingest","chunk"])`), prints `agent_card()["name"]`, calls `call_agent`, prints the JSON result.
- README: how to start (`.venv/bin/langgraph dev --no-browser`), the endpoint, payload format, reply format, `RAGPIPE_ALLOWED_ROOTS` / `RAGPIPE_DATA_ROOT`, calling from Python in-process (`ragpipe.agent.graph.graph.invoke(...)`) and over A2A (`call_agent`), how to disable A2A (`"http": {"disable_a2a": true}`).

- [ ] **Step 1: Install** — `.venv/bin/pip install -e '.[dev,tokens]'` after adding `langgraph-cli[inmem]`; Expected: `langgraph --version` prints a version, and `pip show langgraph-api` shows `>= 0.4.21`.
- [ ] **Step 2: Live check (one command: start server in background, wait, call, stop)** — start `langgraph dev --no-browser --port 2024`, poll `/ok` until ready, then run `examples/call_ingestion_agent.py`. Expected: agent card name printed; result `status: ok` with `counts.parents == 278` and `counts.chunks == 1224` (same as the CLI run on the LegalBench subset); a second call with `stages: [chunk]` and `chunking.strategy: recursive` via `--set`-equivalent payload returns `status: ok`. A call with `ingestion.paths: ['/etc']` returns `status: error`.
- [ ] **Step 3: Full suite** — `.venv/bin/pytest -q` → all pass.
- [ ] **Step 4: Commit** — `git add langgraph.json examples/call_ingestion_agent.py pyproject.toml README.md .gitignore && git commit -m "feat: serve the ingestion agent over A2A with langgraph dev"`
