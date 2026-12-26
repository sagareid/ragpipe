"""The query graph: search, rerank, generate. Fake store and fake models, no network."""

import json

import pytest
from test_generate import fake, gemini, offline, reply, response, waits  # noqa: F401
from test_observability import clean_env, keys, payload, real_langfuse  # noqa: F401
from test_rerank import model  # noqa: F401  (the fake reranker)
from test_retrieve import FakeStore, chunk, config

from ragpipe.indexing.prepare import IndexingError
from ragpipe.observability import tracing
from ragpipe.query import graph as query_graph
from ragpipe.query.generate import AnswerError
from ragpipe.query.graph import ask, build_query_graph
from ragpipe.query.retrieve import Searcher

QUESTION = "QUESTION-how long is the apple notice"


def cfg_of(tmp_path, llm=None, retrieval=None, **extra):
    return config(tmp_path, retrieval=retrieval or {}, llm={"model": "fake-gemini", **(llm or {})},
                  **extra)


def store():
    return FakeStore((chunk("a", "pear PASSAGE-one", 0), 0.9),
                     (chunk("b", "apple apple PASSAGE-two", 10), 0.8))


def nodes_run(graph, question=QUESTION):
    return [name for step in graph.stream({"question": question}, stream_mode="updates")
            for name in step]


def test_graph_nodes_and_no_checkpointer(tmp_path):
    graph = build_query_graph(Searcher(cfg_of(tmp_path), store()), fake())
    assert set(graph.get_graph().nodes) == {"__start__", "search", "rerank", "generate", "__end__"}
    assert graph.checkpointer is False


def test_rerank_node_skipped_when_off(tmp_path, model):
    off = build_query_graph(Searcher(cfg_of(tmp_path), store()), fake())
    assert nodes_run(off) == ["search", "generate"] and model.loads == []
    on = build_query_graph(Searcher(cfg_of(tmp_path, retrieval={"rerank": {}}), store()), fake())
    assert nodes_run(on) == ["search", "rerank", "generate"] and model.calls == 1


def test_graph_answers_from_the_reranked_sources(tmp_path, model):
    cfg = cfg_of(tmp_path, retrieval={"rerank": {}, "max_sources": 1})
    llm = fake(reply("Thirty days [1]."))
    out = build_query_graph(Searcher(cfg, store()), llm).invoke({"question": QUESTION})
    result = out["result"]
    assert [s.chunk_ids for s in result.sources] == [["b"]] == [c.chunk_ids for c in result.citations]


def test_one_searcher_serves_many_questions(tmp_path, model):
    cfg = cfg_of(tmp_path, retrieval={"rerank": {}})
    searcher, llm = Searcher(cfg, store()), fake()
    graph = build_query_graph(searcher, llm)
    for _ in range(3):
        graph.invoke({"question": QUESTION})
        ask(QUESTION, cfg, searcher=searcher, llm=llm)
    assert model.loads == ["cpu"] and len(llm.prompts) == 6


def test_ask_opens_the_index_and_builds_the_model(tmp_path, monkeypatch):
    llm, opened = fake(), []
    monkeypatch.setattr(query_graph, "check_ask_ready", lambda cfg: None)
    monkeypatch.setattr(query_graph, "open_store", lambda cfg: opened.append(cfg) or store())
    monkeypatch.setattr(query_graph, "build_llm", lambda settings: llm)
    result = ask(QUESTION, cfg_of(tmp_path))
    assert result.question == QUESTION and result.citations and len(opened) == 1


def test_ask_checks_before_opening_anything(tmp_path, monkeypatch):
    monkeypatch.setattr(query_graph, "open_store", lambda cfg: pytest.fail("opened the index"))
    with pytest.raises(ValueError, match="question"):
        ask("   ", cfg_of(tmp_path))
    with pytest.raises(ValueError, match="llm block|GOOGLE_API_KEY|pip install"):
        ask(QUESTION, config(tmp_path))


def test_nothing_saved_to_disk_but_usage(tmp_path):
    cfg = cfg_of(tmp_path)
    ask(QUESTION, cfg, searcher=Searcher(cfg, store()), llm=fake())
    assert [p.name for p in (tmp_path / "data").iterdir()] == ["usage.jsonl"]


def test_callbacks_reach_every_step(tmp_path, model):
    from test_observability import Recorder

    recorder = Recorder()
    cfg = cfg_of(tmp_path, retrieval={"rerank": {}})
    ask(QUESTION, cfg, callbacks=[recorder], searcher=Searcher(cfg, store()), llm=fake())
    assert {"search", "rerank", "generate"} <= set(recorder.chains)
    assert len(recorder.roots) == 1


def traced_ask(tmp_path, gemini, model, **observability):
    cfg = cfg_of(tmp_path, llm={"model": "gemini-test"}, retrieval={"rerank": {}},
                 observability=observability)
    with tracing(cfg, "ragpipe ask", ["cli", "ask"]) as tracer:
        return ask(QUESTION, cfg, callbacks=tracer.callbacks, searcher=Searcher(cfg, store()))


def test_ask_traced(tmp_path, real_langfuse, gemini, model):
    traced_ask(tmp_path, gemini, model)
    spans = real_langfuse.spans.get_finished_spans()
    by_name = {s.name: s for s in spans}
    assert {"search", "rerank", "generate"} <= set(by_name)
    assert len({s.context.trace_id for s in spans}) == 1
    [generation] = [s for s in spans
                    if s.attributes.get("langfuse.observation.type") == "generation"]
    assert generation.attributes["langfuse.observation.model.name"] == "gemini-test"
    usage = json.loads(generation.attributes["langfuse.observation.usage_details"])
    assert usage["input"] == 40
    assert usage.get("output", 0) + usage.get("output_reasoning", 0) == 11
    everything = payload(real_langfuse)
    assert QUESTION in everything and "PASSAGE-two" in everything
    assert "AIza-fake-google-key-0011" not in everything


def test_ask_traced_without_content(tmp_path, real_langfuse, gemini, model):
    gemini.script = [(200, response("ANSWER-thirty days [1]"))]
    traced_ask(tmp_path, gemini, model, capture_content=False)
    everything = payload(real_langfuse)
    assert real_langfuse.spans.get_finished_spans()
    for text in (QUESTION, "PASSAGE-one", "PASSAGE-two", "ANSWER-thirty"):
        assert text not in everything


def test_failed_call_traced_without_the_key(tmp_path, real_langfuse, gemini, model):
    gemini.script = [(400, {"error": {"code": 400, "status": "X",
                                      "message": "key AIza-fake-google-key-0011 rejected"}})]
    with pytest.raises(AnswerError) as caught:
        traced_ask(tmp_path, gemini, model)
    assert "AIza-fake-google-key-0011" not in str(caught.value)
    assert "AIza-fake-google-key-0011" not in payload(real_langfuse)


@pytest.mark.parametrize("problem", ["no keys", "no server"])
def test_langfuse_problem_never_stops_an_answer(tmp_path, monkeypatch, problem):
    if problem == "no server":
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-fake-public-0001")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-fake-secret-0002")
        monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    cfg = cfg_of(tmp_path, observability={})
    with tracing(cfg, "ragpipe ask", []) as tracer:
        result = ask(QUESTION, cfg, callbacks=tracer.callbacks,
                     searcher=Searcher(cfg, store()), llm=fake())
    assert result.citations


def test_ask_on_an_old_index_sends_nothing_to_gemini(tmp_path):
    cfg = cfg_of(tmp_path, chunking={"strategy": "small_to_big", "title_in_chunks": True})
    llm = fake()
    with pytest.raises(IndexingError, match="built without titles"):
        ask(QUESTION, cfg, searcher=Searcher(cfg, store()), llm=llm)
    assert llm.prompts == []
