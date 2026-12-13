"""Example calling agent: fill in the ingestion agent's YAML config and send it over A2A.

Start the agent first:  .venv/bin/langgraph dev --no-browser
Then run:               .venv/bin/python examples/call_ingestion_agent.py [config.yaml]
"""

import json
import sys

import yaml

from ragpipe.agent.client import agent_card, build_payload, call_agent

config_path = sys.argv[1] if len(sys.argv) > 1 else "configs/legalbench.yaml"
config = yaml.safe_load(open(config_path))

card = agent_card()
print(f"calling agent: {card.get('name')} ({card.get('url')})")

payload = build_payload(config, stages=["ingest", "chunk"])
result = call_agent(payload)
print(json.dumps(result, indent=2))
