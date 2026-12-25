"""Build and run the ingestion graph with a SQLite checkpointer."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy

from ragpipe.chunking.strategies import CHUNKERS
from ragpipe.config import Config
from ragpipe.graph import nodes
from ragpipe.graph.state import PipelineState


class ApprovalPending(Exception):
    """The run is paused for an approval and this caller cannot give one."""


def build_ingestion_graph(checkpointer: BaseCheckpointSaver | None = None):
    chunk_nodes = [nodes.chunk_node_name(name) for name in CHUNKERS]
    g = StateGraph(PipelineState)

    def add(name, node, **options):
        g.add_node(name, nodes.without_secrets(node), **options)

    add("plan", nodes.plan)
    add("ingest_files", nodes.ingest_files_node)
    add("crawl_web", nodes.crawl_web_node, retry_policy=RetryPolicy(max_attempts=3))
    add("merge_dedupe", nodes.merge_dedupe)
    for name in CHUNKERS:
        add(nodes.chunk_node_name(name), nodes.make_chunk_node(name))
    add("validate", nodes.validate)
    # Both only read, or can be run again to finish the job, so a network error is retried.
    retry = RetryPolicy(max_attempts=3, retry_on=nodes.is_network_error)
    add("approve_index", nodes.approve_index, retry_policy=retry)
    add("embed_index", nodes.embed_index_node, retry_policy=retry)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", nodes.route_after_plan,
                            ["ingest_files", "crawl_web", *chunk_nodes, "approve_index", END])
    g.add_edge("ingest_files", "merge_dedupe")
    g.add_edge("crawl_web", "merge_dedupe")
    g.add_conditional_edges("merge_dedupe", nodes.route_to_chunker, [*chunk_nodes, END])
    for name in chunk_nodes:
        g.add_edge(name, "validate")
    g.add_conditional_edges("validate", nodes.route_after_validate, ["approve_index", END])
    g.add_conditional_edges("approve_index", nodes.route_after_approval, ["embed_index", END])
    g.add_edge("embed_index", END)
    return g.compile(checkpointer=checkpointer)


def run_pipeline(config: Config, stages: Sequence[str], run_id: str | None = None,
                 resume: bool = False, callbacks: Sequence = (),
                 approve: Callable[[dict], bool] | None = None,
                 approved_count: int | None = None) -> dict:
    """Run or resume the graph. ``approve`` is asked before the index shrinks a lot; without
    it the run never pauses. ``approved_count`` accepts, for a new run, a shrink to exactly
    that many chunks."""
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run_id = run_id or uuid4().hex
    with SqliteSaver.from_conn_string(str(out / "checkpoints.sqlite")) as saver:
        graph = build_ingestion_graph(saver)
        run_cfg = {"configurable": {"thread_id": run_id}}
        if callbacks:
            run_cfg |= {"callbacks": list(callbacks), "metadata": {"run_id": run_id}}
        can_ask = approve is not None
        if not resume:
            initial = {"config": config.model_dump(mode="json"), "stages": list(stages),
                       "counts": {}, "errors": [], "can_ask": can_ask,
                       "approved_count": approved_count}
        else:
            saved = graph.get_state(run_cfg)
            if not saved.values:
                raise ValueError(f"no run with id {run_id!r} in {out / 'checkpoints.sqlite'}")
            if not can_ask and any(task.interrupts for task in saved.tasks):
                raise ApprovalPending(f"run {run_id} is waiting for the approval of a large "
                                      "deletion")
            initial = None
            # Who resumes may not be who started: a terminal now, or none.
            if (saved.next and "index" in saved.values.get("stages", [])
                    and saved.values.get("can_ask") != can_ask):
                initial = Command(update={"can_ask": can_ask})
        # Each step is on disk before the next starts: a run that is stopped or killed then
        # loses only the step it was in. (The default writes in the background.)
        state = graph.invoke(initial, run_cfg, durability="sync")
        while approve is not None and state.get("__interrupt__"):
            pause = state["__interrupt__"][0].value
            answer = {"approved": bool(approve(pause)), "recorded": pause["recorded"],
                      "new": pause["new"]}
            state = graph.invoke(Command(resume=answer), run_cfg, durability="sync")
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
