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
