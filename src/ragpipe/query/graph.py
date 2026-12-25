"""The query graph: search, rerank (when on), generate.

It has no checkpointer, so questions and passages are not saved.
"""

from __future__ import annotations

from typing import Sequence, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ragpipe.config import Config
from ragpipe.query.generate import QAResult, answer_question, build_llm, check_ask_ready
from ragpipe.query.retrieve import Searcher, check_question, open_store


class QueryState(TypedDict, total=False):
    question: str
    candidates: list[tuple[Document, float]]
    result: QAResult


def build_query_graph(searcher: Searcher, llm: BaseChatModel) -> CompiledStateGraph:
    """A graph that takes ``{"question": ...}`` and adds ``result``, a ``QAResult``.

    Its settings are ``searcher.cfg``, which needs an ``llm`` block. It can be invoked for
    many questions.
    """
    cfg = searcher.cfg
    if cfg.llm is None:
        raise ValueError("answering needs an llm block in the config")

    def search(state: QueryState) -> dict:
        return {"candidates": searcher.search(state["question"])}

    def rerank(state: QueryState) -> dict:
        return {"candidates": searcher.rerank(state["question"], state["candidates"])}

    def generate(state: QueryState) -> dict:
        sources = searcher.sources(state["candidates"])
        return {"result": answer_question(state["question"], sources, llm, cfg)}

    def after_search(state: QueryState) -> str:
        return "generate" if cfg.retrieval.rerank is None else "rerank"

    graph = StateGraph(QueryState)
    graph.add_node("search", search)
    graph.add_node("rerank", rerank)
    graph.add_node("generate", generate)
    graph.add_edge(START, "search")
    graph.add_conditional_edges("search", after_search, ["rerank", "generate"])
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", END)
    return graph.compile(checkpointer=False)


def ask(question: str, cfg: Config, callbacks: Sequence = (), *,
        searcher: Searcher | None = None, llm: BaseChatModel | None = None) -> QAResult:
    """Answer one question. Pass a ``searcher`` to reuse its models for many questions."""
    check_question(question)
    if llm is None:
        check_ask_ready(cfg)
        llm = build_llm(cfg.llm)
    if searcher is None:
        searcher = Searcher(cfg, open_store(cfg))
        searcher.load()
    graph = build_query_graph(searcher, llm)
    state = graph.invoke({"question": question},
                         config={"callbacks": list(callbacks), "run_name": "ragpipe ask"})
    return state["result"]
