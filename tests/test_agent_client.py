# tests/test_agent_client.py
import json, httpx, respx, yaml
from ragpipe.agent.client import build_payload, call_agent
from ragpipe.config import Config

BASE = "http://127.0.0.1:2024"
ASSISTANT = "6f1c2b8e-0000-4000-8000-000000000001"
URL = f"{BASE}/a2a/{ASSISTANT}"


def mock_search():
    return respx.post(f"{BASE}/assistants/search").respond(
        200, json=[{"assistant_id": ASSISTANT, "graph_id": "ingestion_agent"}])
RESULT = {"status": "ok", "run_id": "r1", "counts": {"chunks": 3}}

def test_build_payload_roundtrip():
    text = build_payload({"chunking": {"strategy": "recursive"}}, stages=["chunk"])
    assert yaml.safe_load(text) == {"chunking": {"strategy": "recursive"}, "stages": ["chunk"]}
    assert "output_dir" in yaml.safe_load(build_payload(Config()))

@respx.mock
def test_client_sends_message_send_and_reads_artifact():
    search = mock_search()
    route = respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "kind": "task", "artifacts": [{"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}]}})
    assert call_agent("chunking: {strategy: recursive}") == RESULT
    sent = json.loads(route.calls[0].request.content)
    assert sent["method"] == "message/send"
    assert sent["params"]["message"]["parts"] == [{"kind": "text", "text": "chunking: {strategy: recursive}"}]
    assert "contextId" not in sent["params"]["message"]

@respx.mock
def test_client_reads_status_message_fallback():
    mock_search()
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "status": {"message": {"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}}}})
    assert call_agent("x: 1") == RESULT

@respx.mock
def test_client_reads_v1_task_wrapper():
    mock_search()
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {"task": {
        "artifacts": [{"parts": [{"text": json.dumps(RESULT)}]}]}}})
    assert call_agent("x: 1") == RESULT

@respx.mock
def test_client_raises_on_jsonrpc_error():
    mock_search()
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "error": {"code": -32602, "message": "Invalid thread ID"}})
    try:
        call_agent("x: 1", context_id="not-a-uuid")
    except RuntimeError as exc:
        assert "-32602" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


@respx.mock
def test_client_resolves_graph_name_to_assistant_uuid():
    search = mock_search()
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "artifacts": [{"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}]}})
    assert call_agent("x: 1", assistant_id="ingestion_agent") == RESULT
    assert json.loads(search.calls[0].request.content)["graph_id"] == "ingestion_agent"


@respx.mock
def test_client_uses_uuid_as_is():
    search = mock_search()
    respx.post(URL).respond(200, json={"jsonrpc": "2.0", "id": "1", "result": {
        "artifacts": [{"parts": [{"kind": "text", "text": json.dumps(RESULT)}]}]}})
    assert call_agent("x: 1", assistant_id=ASSISTANT) == RESULT
    assert not search.called
