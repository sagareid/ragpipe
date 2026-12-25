"""Build and run the ingestion graph with a SQLite checkpointer."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from ragpipe.chunking.strategies import CHUNKERS
from ragpipe.config import Config
from ragpipe.graph import nodes
from ragpipe.graph.state import PipelineState


def build_ingestion_graph(checkpointer: BaseCheckpointSaver | None = None):
    chunk_nodes = [nodes.chunk_node_name(name) for name in CHUNKERS]
    g = StateGraph(PipelineState)
    g.add_node("plan", nodes.plan)
    g.add_node("ingest_files", nodes.ingest_files_node)
    g.add_node("crawl_web", nodes.crawl_web_node, retry_policy=RetryPolicy(max_attempts=3))
    g.add_node("merge_dedupe", nodes.merge_dedupe)
    for name in CHUNKERS:
        g.add_node(nodes.chunk_node_name(name), nodes.make_chunk_node(name))
    g.add_node("validate", nodes.validate)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", nodes.route_after_plan,
                            ["ingest_files", "crawl_web", *chunk_nodes, END])
    g.add_edge("ingest_files", "merge_dedupe")
    g.add_edge("crawl_web", "merge_dedupe")
    g.add_conditional_edges("merge_dedupe", nodes.route_to_chunker, [*chunk_nodes, END])
    for name in chunk_nodes:
        g.add_edge(name, "validate")
    g.add_edge("validate", END)
    return g.compile(checkpointer=checkpointer)


def run_pipeline(config: Config, stages: Sequence[str], run_id: str | None = None,
                 resume: bool = False, callbacks: Sequence = ()) -> dict:
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or uuid4().hex
    with SqliteSaver.from_conn_string(str(out / "checkpoints.sqlite")) as saver:
        graph = build_ingestion_graph(saver)
        run_cfg = {"configurable": {"thread_id": run_id}}
        if callbacks:
            run_cfg |= {"callbacks": list(callbacks), "metadata": {"run_id": run_id}}
        if resume and not graph.get_state(run_cfg).values:
            raise ValueError(f"no run with id {run_id!r} in {out / 'checkpoints.sqlite'}")
        initial = None if resume else {
            "config": config.model_dump(mode="json"), "stages": list(stages),
            "counts": {}, "errors": []}
        state = graph.invoke(initial, run_cfg)
    return {**state, "run_id": run_id}


def stored_run(output_dir: Path, run_id: str) -> dict | None:
    """The saved state (config, stages, ...) of a checkpointed run, or None if unknown."""
    db = Path(output_dir) / "checkpoints.sqlite"
    if not db.exists():
        return None
    with SqliteSaver.from_conn_string(str(db)) as saver:
        values = build_ingestion_graph(saver).get_state(
            {"configurable": {"thread_id": run_id}}).values
    return values or None
