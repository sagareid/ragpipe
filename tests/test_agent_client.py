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
