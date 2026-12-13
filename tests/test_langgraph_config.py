import json
from pathlib import Path


def test_langgraph_json_describes_payload():
    cfg = json.loads((Path(__file__).parent.parent / "langgraph.json").read_text())
    entry = cfg["graphs"]["ingestion_agent"]
    assert entry["path"] == "./src/ragpipe/agent/graph.py:graph"
    assert "YAML" in entry["description"] and "output_dir" in entry["description"]
