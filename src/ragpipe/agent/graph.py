"""The ingestion agent: a messages-based LangGraph graph wrapping the phase 1 pipeline.

The caller sends its YAML config as the text of a user message; the agent runs the
pipeline exactly as asked (no LLM) and replies with one JSON message.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from ragpipe.agent.request import STAGES, check_crawl, check_paths, message_text, parse_request
from ragpipe.config import Config
from ragpipe.graph.builder import run_pipeline, stored_run
from ragpipe.graph.nodes import FAILING_STAGES
from ragpipe.lock import BusyError, output_lock, output_locks  # noqa: F401

log = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def _error(message: str) -> dict[str, Any]:
    return {"status": "error", "run_id": None, "counts": {}, "paths": {},
            "errors": [], "message": message}


def _summarise(exc: ValidationError) -> str:
    return "invalid config: " + "; ".join(
        f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors())


def _check(config: Config, stages: list[str]) -> None:
    """Every request, and every stored run it resumes, must pass this."""
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown:  # "index" spends the owner's key and GPU
        raise ValueError(f"stage(s) {unknown} are not allowed for agent calls; "
                         f"allowed: {list(STAGES)}")
    check_paths(config)
    check_crawl(config, stages)


def handle_request(text: str) -> dict[str, Any]:
    try:
        request = parse_request(text)
        _check(request.config, request.stages)
        folders = [request.config.output_dir]
        if request.resume is not None:
            # a resumed run executes its *stored* config, so that is what must pass the checks
            stored = stored_run(request.config.output_dir, request.resume)
            if stored is None:
                raise ValueError(f"no run with id {request.resume!r} in {request.config.output_dir}")
            stored_config = Config.model_validate(stored["config"])
            _check(stored_config, stored.get("stages", []))
            folders.append(stored_config.output_dir)
        with output_locks(*folders):
            state = run_pipeline(request.config, request.stages, run_id=request.resume,
                                 resume=request.resume is not None)
    except ValidationError as exc:
        return _error(_summarise(exc))
    except (ValueError, FileNotFoundError) as exc:
        return _error(str(exc))
    except Exception as exc:  # never leak a traceback to the calling agent
        log.exception("ingestion agent run failed")
        return _error(f"pipeline failed: {type(exc).__name__}: {exc}")

    errors = state.get("errors", [])
    failed = any(e["stage"] in FAILING_STAGES for e in errors)
    return {
        "status": "failed" if failed else "ok",
        "run_id": state["run_id"],
        "counts": state.get("counts", {}),
        "paths": {"documents": state.get("documents_path"),
                  "chunks": state.get("chunks_path"),
                  "parents": state.get("parents_path")},
        "errors": errors,
        "message": "pipeline reported failures" if failed else "pipeline completed",
    }


def run_ingestion(state: AgentState) -> dict:
    last = next((m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None)
    result = _error("no user message with a payload") if last is None \
        else handle_request(message_text(last.content))
    return {"messages": [AIMessage(content=json.dumps(result))]}


def build_agent_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("run_ingestion", run_ingestion)
    g.add_edge(START, "run_ingestion")
    g.add_edge("run_ingestion", END)
    return g.compile(checkpointer=checkpointer)


graph = build_agent_graph()
