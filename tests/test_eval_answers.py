"""`ragpipe eval answers`: sampling, scoring, the report, the daily cap and Langfuse.

Fake chat models, a fake store and a fake Langfuse client; no network and no key. A few tests
use the real Langfuse SDK with its HTTP transport replaced, and skip without it.
"""

import json
import logging
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from typer.testing import CliRunner

from ragpipe import cli, observability
from ragpipe.cli import app
from ragpipe.config import Config
from ragpipe.documents import finalize_documents
from ragpipe.evaluation import answers, retrieval
from ragpipe.evaluation.legalbench import EvalItem, GoldSpan, load_items
from ragpipe.indexing import stores
from ragpipe.io import write_jsonl
from ragpipe.observability import Tracer
from ragpipe.query import generate

runner = CliRunner()
GOOGLE_KEY = "AIza-fake-google-key-0012"
SECRET_KEY = "sk-lf-fake-secret-0012"
BENCHMARKS = ("privacy_qa", "contractnli")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No real .env, no real key, no waiting and fresh warnings."""
    monkeypatch.chdir(tmp_path)
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "PINECONE_API_KEY", "LANGFUSE_SECRET_KEY",
                 "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL", "LANGFUSE_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(generate, "_sleep", lambda seconds: None)
    monkeypatch.setattr(retrieval, "_sleep", lambda seconds: None)
    observability.reset_warnings()
    yield
    observability.reset_warnings()


# --- a small made-up corpus -------------------------------------------------


def question_of(benchmark, n):
    return f"QUESTION {benchmark} number {n}?"


def gold_of(benchmark, n):
    return f"GOLD passage {n} of {benchmark}."


class Store:
    """Returns the chunk that holds the gold text of the question asked, and notes whether two
    searches ever ran at once."""

    def __init__(self, chunks, fail=None):
        self.chunks, self.fail = chunks, fail
        self.calls, self.busy, self.overlapped = [], 0, False

    def similarity_search_with_score(self, query, k=4, **kwargs):
        self.busy += 1
        self.overlapped |= self.busy > 1
        try:
            time.sleep(0.005)
            self.calls.append(query)
            if self.fail:
                self.fail(query)
            return [(self.chunks[query], 0.9)] if query in self.chunks else []
        finally:
            self.busy -= 1


class Bench:
    """``n`` questions per benchmark, the documents they are about, and the config."""

    def __init__(self, root: Path, n=3, **settings):
        corpus, out = root / "corpus", root / "data"
        docs, paths = [], []
        chunks = {}
        for benchmark in BENCHMARKS:
            tests = []
            (corpus / benchmark).mkdir(parents=True, exist_ok=True)
            for i in range(n):
                gold = gold_of(benchmark, i)
                text = f"Heading {benchmark} {i}.\n{gold}\nSomething else {i}."
                path = corpus / benchmark / f"doc{i}.txt"
                path.write_text(text, encoding="utf-8")
                start = text.index(gold)
                source = str(path.resolve())
                docs.append(Document(page_content=text, metadata={"source": source}))
                tests.append({"query": question_of(benchmark, i), "snippets": [{
                    "file_path": f"{benchmark}/doc{i}.txt",
                    "span": [start, start + len(gold)], "answer": gold}]})
                chunks[question_of(benchmark, i)] = Document(page_content=gold, metadata={
                    "chunk_id": f"{benchmark}-{i}", "source": source, "title": f"doc{i}",
                    "start_index": start})
            path = root / f"{benchmark}.json"
            path.write_text(json.dumps({"tests": tests}), encoding="utf-8")
            paths.append(str(path))
        out.mkdir(exist_ok=True)
        write_jsonl(out / "documents.jsonl", finalize_documents(docs, "txt"))
        self.data = {
            "output_dir": str(out),
            "embedding": {"provider": "huggingface", "model": "test/fake"},
            "vector_store": {"provider": "chroma"},
            "evaluation": {"benchmarks": paths, "corpus_root": str(corpus)},
            "llm": {"model": "fake-gemini", "max_retries": 0},
        }
        for key, value in settings.items():
            self.data[key] = {**self.data.get(key, {}), **value}
        self.root, self.out, self.store = root, out, Store(chunks)

    @property
    def cfg(self) -> Config:
        return Config.model_validate(self.data)

    def items(self):
        return load_items(self.cfg)[0]

    def yaml(self) -> Path:
        path = self.root / "config.yaml"
        path.write_text(json.dumps(self.data), encoding="utf-8")  # JSON is YAML
        return path

    def usage(self) -> list:
        path = self.out / "usage.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def reports(self) -> list:
        return sorted((self.out / "eval").glob("*"))


@pytest.fixture
def bench(tmp_path):
    return Bench(tmp_path)


# --- the fake model: answers and verdicts -----------------------------------


class Status(Exception):
    def __init__(self, code, message="boom"):
        super().__init__(message)
        self.code = code


def message(content, finish="STOP"):
    return AIMessage(content=content, response_metadata={"finish_reason": finish},
                     usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


def answer_message(text="It says so [1].", cited=(1,)):
    return message(json.dumps({"answer": text, "cited_ids": list(cited)}))


def verdict_message(faithful=True, correctness=2, reason="It matches."):
    return message(json.dumps({"faithful": faithful, "correctness": correctness,
                               "reason": reason}))


def judged(human: str) -> dict:
    """The data block of a judge prompt."""
    return json.loads(human.split(">>\n", 1)[1].rsplit("\n<<END DATA", 1)[0])


class Gemini(BaseChatModel):
    """``on_answer(question)`` and ``on_judge(data)`` give the replies; an exception is raised."""

    model: str = "fake-gemini"
    on_answer: object = None
    on_judge: object = None
    answers: list = []  # the questions answered
    verdicts: list = []  # the data judged

    @property
    def _llm_type(self):
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        schema = kwargs["schema"]
        human = messages[-1].content
        if schema == "Answer":
            question = human.rsplit("Question: ", 1)[1]
            self.answers.append(question)
            reply = self.on_answer(question) if self.on_answer else answer_message()
        else:
            data = judged(human)
            self.verdicts.append(data)
            reply = self.on_judge(data) if self.on_judge else verdict_message()
        if isinstance(reply, BaseException):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def with_structured_output(self, schema, include_raw=False, **kwargs):
        assert include_raw
        return self.bind(schema=schema.__name__) | RunnableLambda(
            lambda raw: {"raw": raw, "parsed": None, "parsing_error": None})


def gemini(**hooks):
    return Gemini(answers=[], verdicts=[], **hooks)


def run(bench, llm=None, items=None, store=None, **kwargs):
    llm = llm or gemini()
    return answers.evaluate_answers(bench.cfg, store or bench.store,
                                    bench.items() if items is None else items,
                                    llm=llm, judge_llm=llm, **kwargs)


def by_question(report):
    return {record["question"]: record for record in report["questions"]}


@pytest.fixture
def command(monkeypatch, bench):
    """`ragpipe eval answers` on the bench, with the fake model and store."""
    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    llm = gemini()
    state = SimpleNamespace(llm=llm, opened=[], built=[])
    monkeypatch.setattr(stores, "check_index_ready", lambda cfg: None)
    monkeypatch.setattr(generate, "_installed", lambda name: True)
    monkeypatch.setattr(generate, "build_llm",
                        lambda settings, model=None: state.built.append(model) or state.llm)
    monkeypatch.setattr(retrieval, "open_index",
                        lambda cfg: state.opened.append(cfg) or bench.store)

    def invoke(*args, **data):
        bench.data.update(data)
        return runner.invoke(app, ["eval", "answers", "-c", str(bench.yaml()), *args])

    state.invoke = invoke
    return state


def report_of(bench):
    [path] = bench.reports()
    assert path.name.startswith("answers-") and path.suffix == ".json"
    return json.loads(path.read_text())


# --- the sample --------------------------------------------------------------


def item(benchmark, n, question=None):
    return EvalItem(id=f"{benchmark}-{n}", question=question or question_of(benchmark, n),
                    spans=[GoldSpan("a.txt", 0, 1, "x")], benchmark=benchmark)


def pool(privacy=10, contract=30):
    return ([item("privacy_qa", i) for i in range(privacy)]
            + [item("contractnli", i) for i in range(contract)])


def ids(sample):
    return [one.id for one in sample]


def test_sample_is_stable():
    sample = answers.sample_items(pool(), 7, seed=7)
    assert ids(sample) == ids(answers.sample_items(pool(), 7, seed=7))
    assert ids(sample) == ids(answers.sample_items(list(reversed(pool())), 7, seed=7))
    counts = Counter(one.benchmark for one in sample)
    assert sorted(counts.values()) == [3, 4] and set(counts) == set(BENCHMARKS)
    assert set(ids(sample)) != set(ids(answers.sample_items(pool(), 7, seed=8)))
    assert set(ids(answers.sample_items(pool(), 4, seed=7))) <= set(ids(sample))


def test_sample_takes_from_the_other_benchmark_when_one_is_short():
    sample = answers.sample_items(pool(2, 30), 10, seed=7)
    assert Counter(one.benchmark for one in sample) == {"privacy_qa": 2, "contractnli": 8}
    assert len(answers.sample_items(pool(2, 3), 99, seed=7)) == 5


def test_sample_holds_no_question_twice():
    doubled = pool(3, 3) + [item("privacy_qa", 90, question_of("privacy_qa", 0)),
                            item("contractnli", 91, question_of("privacy_qa", 1)),
                            item("contractnli", 0)]
    sample = answers.sample_items(doubled, 99, seed=7)
    assert len(sample) == len({one.question for one in sample}) == 6
    assert ids(sample) == ids(answers.sample_items(list(reversed(doubled)), 99, seed=7))
    # a skipped duplicate does not cost its benchmark a turn
    assert Counter(one.benchmark for one in answers.sample_items(doubled, 4, seed=7)) == {
        "privacy_qa": 2, "contractnli": 2}


@pytest.mark.parametrize("n", [0, -1])
def test_sample_of_nothing_is_refused(n):
    with pytest.raises(ValueError, match="at least 1"):
        answers.sample_items(pool(), n, seed=7)


# --- scores ------------------------------------------------------------------


def test_scores_and_record(bench):
    report = run(bench)
    assert report["kind"] == "answers" and report["counts"] == {
        "selected": 6, "scored": 6, "failed": 0}
    record = by_question(report)[question_of("privacy_qa", 0)]
    assert record["scores"] == {"recall": 1.0, "precision": 1.0, "hit": 1.0, "mrr": 1.0,
                                "cited": 1.0, "citation_hits_gold": 1.0, "refused": 0.0,
                                "faithful": 1.0, "correctness": 2}
    assert record["answer"] == "It says so [1]." and record["error"] is None
    assert record["trace_id"] is None and record["refused"] is False
    assert record["verdict"] == {"faithful": True, "correctness": 2, "reason": "It matches."}
    [passage] = record["passages"]
    assert passage["text"] == gold_of("privacy_qa", 0) and passage["cited"] is True
    assert passage["n"] == 1 and passage["source"].endswith("doc0.txt")
    assert [span["text"] for span in record["labelled"]] == [gold_of("privacy_qa", 0)]
    assert report["averages"]["overall"]["correctness"] == {"value": 2.0, "items": 6}
    assert report["averages"]["benchmarks"]["contractnli"]["faithful"] == {
        "value": 1.0, "items": 3}


def test_retrieval_scores_are_those_of_eval_retrieval(bench):
    asked = retrieval.evaluate(bench.cfg, bench.store, bench.items(), [])
    report = run(bench)
    for scored in asked["questions"]:
        mine = by_question(report)[scored["question"]]["scores"]
        assert {name: mine[name] for name in retrieval.METRICS} == scored["scores"]


def test_citation_elsewhere_does_not_hit_gold(bench):
    other = Document(page_content="Heading", metadata={
        **bench.store.chunks[question_of("privacy_qa", 0)].metadata,
        "chunk_id": "h", "start_index": 0})
    other.page_content = "Heading privacy_qa 0."
    bench.store.chunks[question_of("privacy_qa", 0)] = other
    record = by_question(run(bench))[question_of("privacy_qa", 0)]
    assert (record["scores"]["cited"], record["scores"]["citation_hits_gold"]) == (1.0, 0.0)


def test_refusal_not_judged(bench):
    refuse = question_of("privacy_qa", 0)
    llm = gemini(on_answer=lambda q: answer_message("not in the sources", []) if q == refuse
                 else answer_message())
    report = run(bench, llm)
    record = by_question(report)[refuse]
    assert record["refused"] and record["verdict"] is None and record["error"] is None
    assert record["scores"]["correctness"] == 0 and record["scores"]["faithful"] is None
    assert record["scores"]["refused"] == 1.0 and record["scores"]["citation_hits_gold"] == 0.0
    assert len(llm.verdicts) == 5 and refuse not in [data["question"] for data in llm.verdicts]
    overall = report["averages"]["overall"]
    assert overall["faithful"] == {"value": 1.0, "items": 5}
    assert overall["correctness"] == {"value": pytest.approx(10 / 6), "items": 6}


def test_average_of_nothing_is_null(bench):
    report = run(bench, gemini(on_answer=lambda q: answer_message("not in the sources", [])))
    assert report["averages"]["overall"]["faithful"] == {"value": None, "items": 0}
    assert "NaN" not in json.dumps(report)


def test_failed_items_reported(bench, command):
    bad = {question_of("privacy_qa", 0), question_of("contractnli", 1)}
    command.llm = gemini(on_answer=lambda q: message("", "SAFETY") if q in bad
                         else answer_message())
    result = command.invoke("--limit", "5")
    report = report_of(bench)
    failed = [record for record in report["questions"] if record["error"]]
    chosen_bad = bad & set(by_question(report))
    assert len(chosen_bad) == len(failed) >= 1
    assert result.exit_code == 1, result.output
    # 2 of 5: the sample of 5 from 6 questions, made to hold both bad ones
    command.llm = gemini(on_answer=lambda q: message("", "SAFETY") if command.llm.answers.index(q)
                         in (1, 3) else answer_message())
    for path in bench.reports():
        path.unlink()
    result = command.invoke("--limit", "5")
    report = report_of(bench)
    assert result.exit_code == 1 and "3 scored, 2 failed" in result.output, result.output
    assert report["counts"] == {"selected": 5, "scored": 3, "failed": 2}
    assert report["averages"]["overall"]["correctness"] == {"value": 2.0, "items": 3}
    for record in report["questions"]:
        if record["error"]:
            assert "SAFETY" in record["error"] and record["error"] in result.output
            assert record["verdict"] is None and "correctness" not in record["scores"]
            assert record["passages"] and record["scores"]["hit"] == 1.0  # search did work


def test_judge_failure_fails_the_item(bench):
    llm = gemini(on_judge=lambda data: message("nonsense") if "number 0" in data["question"]
                 else verdict_message())
    report = run(bench, llm)
    assert report["counts"] == {"selected": 6, "scored": 4, "failed": 2}
    record = by_question(report)[question_of("privacy_qa", 0)]
    assert "judge" in record["error"] and record["answer"] and record["verdict"] is None
    assert report["averages"]["overall"]["correctness"] == {"value": 2.0, "items": 4}


# --- the cap, outages and interruption ----------------------------------------


def test_cap_checked_before_start(bench, command):
    bench.data["llm"]["daily_request_cap"] = 13
    earlier = json.dumps({"time": datetime.now(timezone.utc).isoformat(), "model": "m"})
    (bench.out / "usage.jsonl").write_text(f"{earlier}\n{earlier}\n")
    result = command.invoke()  # 6 questions: at least 12 requests, 11 remain
    assert result.exit_code == 2, result.output
    assert "12" in result.output and "11" in result.output
    assert command.opened == [] and command.llm.answers == [] and bench.reports() == []
    assert len(bench.usage()) == 2
    bench.data["llm"]["daily_request_cap"] = 14
    assert command.invoke().exit_code == 0


def test_cap_reached_halfway_keeps_the_finished_items(bench, command):
    bench.data["llm"]["daily_request_cap"] = 13
    bench.data["llm"]["max_retries"] = 3
    failures = {"left": 3}

    def flaky(question):
        if failures["left"]:
            failures["left"] -= 1
            return Status(429)
        return answer_message()

    command.llm = gemini(on_answer=flaky)
    result = command.invoke()
    assert result.exit_code == 1, result.output
    report = report_of(bench)
    assert len(bench.usage()) <= 13
    assert 0 < report["counts"]["scored"] < 6 and report["complete"] is False
    assert "daily request cap" in report["stopped"]
    assert all(record["error"] for record in report["questions"] if record["verdict"] is None)


def test_outage_stops_the_run(bench, command, monkeypatch):
    seen = []
    lock, counted = threading.Lock(), threading.Event()
    report_progress = cli._answered

    def progress(done, total):
        counted.set()
        report_progress(done, total)

    monkeypatch.setattr(cli, "_answered", progress)

    def down(question):
        with lock:
            seen.append(question)
            first = len(seen) == 1
        if first:
            return answer_message()
        # Two questions run at once. A failure counted before this success would be reset by
        # it, and a sixth question rightly tried: fail only once the success is counted.
        counted.wait(10)
        return Status(503)

    command.llm = gemini(on_answer=down)
    result = command.invoke()
    report = report_of(bench)
    assert result.exit_code == 1 and report["counts"]["scored"] == 1
    assert "in a row" in report["stopped"]
    assert len(command.llm.answers) <= 5  # not every question was tried
    assert sum(r["error"].startswith("not run") for r in report["questions"] if r["error"]) >= 1


def test_search_outage_is_retried_then_stops(bench):
    def down(query):
        raise ConnectionError("index unreachable")

    bench.store.fail = down
    llm = gemini()
    report = run(bench, llm)
    assert report["counts"]["scored"] == 0 and llm.answers == []
    assert "ConnectionError" in report["questions"][0]["error"] and report["stopped"]
    assert len(bench.store.calls) <= 4 * retrieval.ATTEMPTS


def test_two_questions_at_once_but_one_search(bench):
    barrier = threading.Barrier(2)

    def together(question):
        barrier.wait(timeout=10)  # fails unless two answers are being made at once
        return answer_message()

    report = run(bench, gemini(on_answer=together))
    assert report["counts"]["scored"] == 6 and bench.store.overlapped is False
    assert len(bench.usage()) == 12


def test_concurrent_requests_never_pass_the_cap(tmp_path):
    bench = Bench(tmp_path, n=10, llm={"daily_request_cap": 9})
    report = run(bench)
    assert len(bench.usage()) == 9
    assert report["counts"]["scored"] == 4 and report["stopped"]


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_concurrent_search_of_a_real_index(tmp_path, mode):
    """Chroma and BM25 as used in a run, searched for many questions two at a time."""
    pytest.importorskip("chromadb")
    pytest.importorskip("langchain_chroma")
    if mode == "hybrid":
        pytest.importorskip("rank_bm25")
    import chromadb
    from langchain_chroma import Chroma
    from langchain_core.embeddings import DeterministicFakeEmbedding

    bench = Bench(tmp_path, n=8, retrieval={"mode": mode})
    chunks = list(bench.store.chunks.values())
    write_jsonl(bench.out / "chunks.jsonl", [
        Document(page_content=c.page_content,
                 metadata={**c.metadata, "strategy": "recursive"}) for c in chunks])
    store = Chroma(client=chromadb.EphemeralClient(), collection_name=f"eval-{mode}",
                   embedding_function=DeterministicFakeEmbedding(size=16))
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    report = run(bench, store=store)
    assert report["counts"] == {"selected": 16, "scored": 16, "failed": 0}
    assert all(record["passages"] for record in report["questions"])


@pytest.mark.parametrize("experiment", [False, True])
def test_interrupt_keeps_the_finished_items(bench, command, monkeypatch, experiment):
    if experiment:
        from contextlib import contextmanager

        @contextmanager
        def traced(cfg, name, tags):
            yield Tracer(client=Langfuse())

        monkeypatch.setattr(cli, "tracing", traced)
    seen = []

    def interrupt(question):
        seen.append(question)
        number = len(seen)
        if number == 3:
            os.kill(os.getpid(), signal.SIGINT)
        if number >= 3:
            time.sleep(0.5)  # still under way when the signal arrives
        return answer_message()

    command.llm = gemini(on_answer=interrupt)
    result = command.invoke()
    assert result.exit_code == 1, result.output
    report = report_of(bench)
    assert report["stopped"] == "interrupted" and report["counts"]["selected"] == 6
    assert 1 <= report["counts"]["scored"] < 6
    assert len(command.llm.answers) < 6


def test_reranking_one_at_a_time(bench, monkeypatch):
    from ragpipe.query.rerank import Reranker

    state = {"busy": 0, "most": 0, "calls": 0}

    def rerank(self, question, docs):
        state["busy"] += 1
        state["calls"] += 1
        state["most"] = max(state["most"], state["busy"])
        time.sleep(0.01)
        state["busy"] -= 1
        return [(doc, 1.0) for doc in docs]

    monkeypatch.setattr(Reranker, "rerank", rerank)
    monkeypatch.setattr(Reranker, "load", lambda self: None)
    bench.data["retrieval"] = {"rerank": {}}
    assert run(bench)["counts"]["scored"] == 6
    assert state == {"busy": 0, "most": 1, "calls": 6}


def test_no_passage_at_all_is_a_setup_error(bench, command):
    bench.store.chunks = {}
    result = command.invoke()
    assert result.exit_code == 2 and "no passage" in result.output
    assert bench.reports() == [] and bench.usage() == []


def test_stale_index_is_a_setup_error(bench, command):
    for chunk in bench.store.chunks.values():
        chunk.metadata["start_index"] = 0
    result = command.invoke()
    assert result.exit_code == 2 and "does not match documents.jsonl" in result.output
    assert bench.usage() == []


# --- the command -------------------------------------------------------------


def test_command_passes(bench, command):
    result = command.invoke("--name", "my-run", "--min-faithful", "1", "--min-correct", "2")
    assert result.exit_code == 0, result.output
    assert "6 scored, 0 failed" in result.output
    assert "correctness 2.000 (6)" in result.output and "faithful 1.000 (6)" in result.output
    report = report_of(bench)
    assert report["run_name"] == "my-run" and report["seed"] == 7 and report["limit"] is None


@pytest.mark.parametrize("option,value,hooks", [
    ("--min-faithful", "0.9", {"on_judge": lambda d: verdict_message(faithful=False)}),
    ("--min-correct", "1.5", {"on_judge": lambda d: verdict_message(correctness=1)}),
    # nothing to average: every answer a refusal
    ("--min-faithful", "0", {"on_answer": lambda q: answer_message("not in the sources", [])}),
    ("--min-correct", "0", {"on_answer": lambda q: message("", "SAFETY")}),
])
def test_threshold_exit_1(bench, command, option, value, hooks):
    command.llm = gemini(**hooks)
    result = command.invoke(option, value)
    assert result.exit_code == 1, result.output
    assert option in result.output and report_of(bench)


@pytest.mark.parametrize("option,value", [
    ("--min-faithful", "1.1"), ("--min-faithful", "-0.1"), ("--min-faithful", "nan"),
    ("--min-correct", "2.1"), ("--min-correct", "-1"), ("--min-correct", "nan")])
def test_threshold_outside_its_range(bench, command, option, value):
    result = command.invoke(option, value)
    assert result.exit_code == 2 and option in result.output
    assert command.llm.answers == [] and bench.reports() == []


@pytest.mark.parametrize("problem,match", [
    ("llm", "llm block"), ("evaluation", "evaluation block"), ("limit", "limit"),
    ("corpus", "documents.jsonl"), ("key", "GOOGLE_API_KEY")])
def test_bad_setup_exit_2(bench, command, monkeypatch, problem, match):
    args = []
    if problem == "limit":
        args = ["--limit", "0"]
    elif problem == "corpus":
        (bench.out / "documents.jsonl").unlink()
    elif problem == "key":
        monkeypatch.delenv("GOOGLE_API_KEY")
    else:
        del bench.data[problem]
    result = command.invoke(*args)
    assert result.exit_code == 2 and match in result.output, result.output
    assert bench.reports() == []


def test_limit_and_search_options(bench, command):
    result = command.invoke("--limit", "2", "--no-rerank", "--search", "dense")
    assert result.exit_code == 0, result.output
    report = report_of(bench)
    assert report["counts"]["selected"] == 2 and report["limit"] == 2
    assert {record["benchmark"] for record in report["questions"]} == set(BENCHMARKS)


def test_answer_sample_is_the_default(bench, command):
    bench.data["evaluation"]["answer_sample"] = 4
    assert command.invoke().exit_code == 0
    assert report_of(bench)["counts"]["selected"] == 4


@pytest.mark.parametrize("judge_model,built", [(None, "fake-gemini"), ("other", "other")])
def test_judge_model(bench, command, judge_model, built):
    bench.data["evaluation"]["judge_model"] = judge_model
    assert command.invoke().exit_code == 0
    assert command.built == [None, built]
    report = report_of(bench)
    assert (report["answer_model"], report["judge_model"]) == ("fake-gemini", built)


# --- the report --------------------------------------------------------------


def test_works_without_langfuse(bench, command):
    result = command.invoke(observability={})  # a block, but no keys
    assert result.exit_code == 0, result.output
    report = report_of(bench)
    assert report["counts"]["scored"] == 6 and report["complete"] is True
    for record in report["questions"]:
        assert {"id", "benchmark", "question", "answer", "passages", "labelled", "scores",
                "verdict", "refused", "error", "trace_id"} <= set(record)
    assert {"git_commit", "chunking", "retrieval", "search_mode", "embedding_model", "reranker",
            "answer_model", "judge_model", "created_at", "run_name", "seed"} <= set(report)


def test_reports_are_never_overwritten_and_hold_no_key(bench, command, monkeypatch):
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET_KEY)
    command.llm = gemini(on_judge=lambda d: verdict_message(reason=f"{GOOGLE_KEY} {SECRET_KEY}"))
    assert command.invoke().exit_code == 0
    assert command.invoke().exit_code == 0
    first, second = (path.read_text() for path in bench.reports())
    assert json.loads(first)["run_name"] != json.loads(second)["run_name"]
    for text in (first, second):
        assert GOOGLE_KEY not in text and SECRET_KEY not in text
    assert all(path.name.startswith("answers-") for path in bench.reports())


def test_missing_git_gives_null(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", missing)
    assert answers.git_commit() is None


def test_git_commit_of_this_checkout():
    commit = answers.git_commit()
    assert commit is None or re.fullmatch(r"[0-9a-f]{40}", commit)


# --- Langfuse, faked ----------------------------------------------------------


class Langfuse:
    """The parts of the SDK client that are used, keeping datasets like the server does: an
    item created with an id it has seen is replaced."""

    def __init__(self, broken=()):
        self.datasets, self.runs, self.broken = {}, [], set(broken)
        self._local = threading.local()

    def _check(self, name):
        if name in self.broken:
            raise ConnectionError("Langfuse is unreachable")

    def create_dataset(self, *, name, **kwargs):
        self._check("create_dataset")
        self.datasets.setdefault(name, {})

    def create_dataset_item(self, *, dataset_name, id, input, expected_output=None, metadata=None):
        self._check("create_dataset_item")
        self.datasets[dataset_name][id] = SimpleNamespace(
            id=id, dataset_id="d", input=input, expected_output=expected_output,
            metadata=metadata)

    def get_dataset(self, name):
        self._check("get_dataset")
        return SimpleNamespace(items=list(self.datasets[name].values()))

    def get_current_trace_id(self):
        return getattr(self._local, "trace_id", None)

    def run_experiment(self, *, name, run_name, data, task, evaluators, run_evaluators,
                       max_concurrency, metadata):
        import asyncio

        self._check("run_experiment")
        assert all(isinstance(value, str) for value in metadata.values())
        record = SimpleNamespace(name=name, run_name=run_name, data=data, metadata=metadata,
                                 concurrency=max_concurrency, scores={}, averages=[])
        self.runs.append(record)

        async def everything():
            limit = asyncio.Semaphore(max_concurrency)

            async def one(number, item):
                async with limit:
                    self._local.trace_id = f"trace-{number}"
                    output = await task(item=item)
                    get = item.get if isinstance(item, dict) else vars(item).get
                    scores = [s for evaluator in evaluators for s in evaluator(
                        input=get("input"), output=output,
                        expected_output=get("expected_output"), metadata=get("metadata"))]
                    record.scores[f"trace-{number}"] = (output, scores)
                    self._check("after_item")
                    return output

            results = await asyncio.gather(*(one(n, i) for n, i in enumerate(data)),
                                           return_exceptions=True)
            for evaluator in run_evaluators:
                record.averages += evaluator(item_results=results)

        asyncio.run(everything())
        return SimpleNamespace(experiment_url="https://langfuse.test/run")


def test_dataset_upload_idempotent(bench):
    client = Langfuse()
    run(bench, tracer=Tracer(client=client))
    first = dict(client.datasets["ragpipe-legalbench"])
    run(bench, tracer=Tracer(client=client))
    assert list(client.datasets) == ["ragpipe-legalbench"]
    assert set(client.datasets["ragpipe-legalbench"]) == set(first) and len(first) == 6


def test_experiment(bench):
    client = Langfuse()
    cfg_block = {"observability": {}}
    bench.data.update(cfg_block)
    report = run(bench, tracer=Tracer(client=client), run_name="named",
                 items=bench.items()[:4])
    [recorded] = client.runs
    assert recorded.run_name == report["run_name"] == "named" and recorded.concurrency == 2
    assert len(recorded.data) == 4 and recorded.metadata["answer_model"] == "fake-gemini"
    assert json.loads(recorded.metadata["chunking"])["strategy"] == "recursive"
    assert {record["trace_id"] for record in report["questions"]} == set(recorded.scores)
    for record in report["questions"]:
        output, scores = recorded.scores[record["trace_id"]]
        assert output["item_id"] == record["id"]
        assert str(bench.root) not in json.dumps(output)  # no local path leaves the machine
        sent = {s["name"]: s for s in scores}
        assert sent["correctness"]["value"] == 2 and sent["correctness"]["comment"] == "It matches."
        assert set(sent) == set(record["scores"])
    averages = {s["name"]: s["value"] for s in recorded.averages}
    assert averages["avg_correctness"] == 2.0 and averages["failed_items"] == 0
    assert str(bench.root) not in str([vars(i) for i in client.datasets["ragpipe-legalbench"]
                                       .values()])
    assert report["langfuse_url"] == "https://langfuse.test/run"


def test_without_content_no_text_is_uploaded(bench):
    client = Langfuse()
    bench.data["observability"] = {"capture_content": False}
    report = run(bench, tracer=Tracer(client=client))
    assert report["counts"]["scored"] == 6 and client.datasets == {}
    [recorded] = client.runs
    assert all(set(item["input"]) == {"item_id"} and "expected_output" not in item
               for item in recorded.data)
    assert all("comment" not in score for _, scores in recorded.scores.values()
               for score in scores)
    assert all(record["trace_id"] for record in report["questions"])


@pytest.mark.parametrize("broken", [
    "create_dataset_item", "get_dataset", "run_experiment", "after_item"])
def test_langfuse_failing_never_loses_the_report(bench, caplog, broken):
    client = Langfuse(broken=[broken])
    llm = gemini()
    report = run(bench, llm, tracer=Tracer(client=client))
    assert report["counts"] == {"selected": 6, "scored": 6, "failed": 0}
    assert len(llm.answers) == 6 and len(bench.usage()) == 12  # none asked twice
    if broken != "after_item":
        assert [r for r in caplog.records if "Langfuse" in r.getMessage()]


def test_command_with_langfuse(bench, command, monkeypatch):
    client = Langfuse()

    from contextlib import contextmanager

    @contextmanager
    def traced(cfg, name, tags):
        assert (name, tags) == ("ragpipe eval answers", ["cli", "eval"])
        yield Tracer(client=client)

    monkeypatch.setattr(cli, "tracing", traced)
    result = command.invoke(observability={})
    assert result.exit_code == 0, result.output
    assert "https://langfuse.test/run" in result.output
    assert all(record["trace_id"] for record in report_of(bench)["questions"])


# --- the real SDK -------------------------------------------------------------


@pytest.fixture
def real_langfuse(monkeypatch):
    """The real client, with a small stand-in for the server behind its HTTP transport."""
    langfuse = pytest.importorskip("langfuse")
    import httpx
    from langfuse._client.resource_manager import LangfuseResourceManager
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    sent = SimpleNamespace(spans=InMemorySpanExporter(), requests=[], items={})
    now = "2026-12-25T00:00:00Z"

    def handle(request):
        path, body = request.url.path, request.content.decode()
        sent.requests.append((request.method, path, body))
        if path.endswith("/projects"):
            return httpx.Response(200, json={"data": [{
                "id": "p", "name": "p", "metadata": {},
                "organization": {"id": "o", "name": "o"}}]})
        dataset = {"id": "d", "name": "ragpipe-legalbench", "description": None,
                   "metadata": None, "inputSchema": None, "expectedOutputSchema": None,
                   "projectId": "p", "createdAt": now, "updatedAt": now}
        if "/dataset-items" in path and request.method == "POST":
            data = json.loads(body)
            stored = {"id": data["id"], "status": "ACTIVE", "input": data.get("input"),
                      "expectedOutput": data.get("expectedOutput"),
                      "metadata": data.get("metadata"), "sourceTraceId": None,
                      "sourceObservationId": None, "datasetId": "d",
                      "datasetName": data["datasetName"], "createdAt": now, "updatedAt": now,
                      "mediaReferences": []}
            sent.items[data["id"]] = stored
            return httpx.Response(200, json=stored)
        if "/dataset-items" in path:
            return httpx.Response(200, json={"data": list(sent.items.values()), "meta": {
                "page": 1, "limit": 50, "totalItems": len(sent.items), "totalPages": 1}})
        if "/datasets" in path:
            return httpx.Response(200, json=dataset)
        return httpx.Response(200, json={"id": "s", "successes": [], "errors": []})

    real = langfuse.Langfuse

    def build(**kwargs):  # what tracing() passes, the masks included, is kept
        return real(**kwargs, span_exporter=sent.spans, tracer_provider=TracerProvider(),
                    httpx_client=httpx.Client(transport=httpx.MockTransport(handle)))

    monkeypatch.setattr(langfuse, "Langfuse", build)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-fake-public-0012")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET_KEY)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://127.0.0.1:1")
    LangfuseResourceManager.reset()
    yield sent
    LangfuseResourceManager.reset()


@pytest.mark.parametrize("capture", [True, False])
def test_real_sdk_experiment(bench, real_langfuse, caplog, capture):
    bench.data["observability"] = {"capture_content": capture}
    barrier = threading.Barrier(2)

    def together(question):
        barrier.wait(timeout=10)
        return answer_message("ANSWER-text [1].")

    llm = gemini(on_answer=together,
                 on_judge=lambda data: verdict_message(reason=f"REASON-text {SECRET_KEY}"))
    with observability.tracing(bench.cfg, "ragpipe eval answers", ["cli", "eval"]) as tracer:
        assert tracer.client is not None
        report = run(bench, llm, tracer=tracer)
    assert report["counts"] == {"selected": 6, "scored": 6, "failed": 0}
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR], caplog.text
    assert len(real_langfuse.items) == (6 if capture else 0)
    spans = real_langfuse.spans.get_finished_spans()
    traces = {record["trace_id"] for record in report["questions"]}
    assert len(traces) == 6 and None not in traces
    for trace in traces:  # the answer and the judge are both in the item's trace
        names = [s.name for s in spans if format(s.context.trace_id, "032x") == trace]
        assert {"experiment-item-run", "search", "generate", "judge"} <= set(names), names
    requests = "\n".join(body for _, _, body in real_langfuse.requests)
    for name in ("faithful", "correctness", "avg_correctness", "citation_hits_gold"):
        assert name in requests
    everything = requests + "\n".join(span.to_json() for span in spans)
    assert SECRET_KEY not in everything
    for text in ("QUESTION privacy_qa", "GOLD passage", "ANSWER-text", "REASON-text"):
        assert (text in everything) is capture, text


# --- nothing else starts an evaluation ------------------------------------------


def test_agent_and_index_cannot_evaluate():
    code = ("import sys, ragpipe.agent.graph, ragpipe.graph.builder, ragpipe.indexing.pipeline\n"
            "assert not [m for m in sys.modules if m.startswith('ragpipe.evaluation')]\n")
    subprocess.run([sys.executable, "-c", code], check=True)
    from ragpipe.agent.request import parse_request

    with pytest.raises(ValueError):
        parse_request("stages: [evaluate]")


def test_an_old_index_stops_before_gemini(tmp_path):
    bench = Bench(tmp_path, chunking={"strategy": "small_to_big", "title_in_chunks": True})
    llm = gemini()
    with pytest.raises(ValueError, match="built without titles"):
        run(bench, llm)
    assert llm.answers == [] and llm.verdicts == []
