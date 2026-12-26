"""The demo page and what it shows. Offline: a fake store, a fake chat model and no key."""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document
from typer.testing import CliRunner

from ragpipe import cli
from ragpipe.cli import app
from ragpipe.config import LLMConfig, load_config
from ragpipe.demo import data
from ragpipe.embedding.embedders import EMBEDDERS
from ragpipe.indexing import stores
from ragpipe.io import content_hash
from ragpipe.query import graph as query_graph
from ragpipe.query.usage import UsageLog
from ragpipe.runs import RunStatus, write_status

runner = CliRunner()
APP = Path(data.__file__).with_name("app.py")
GOOGLE_KEY = "AIza-fake-google-key-0077"
PINECONE_KEY = "pcsk-fake-pinecone-key-0077"
HTML = "<script>alert(1)</script> **bold** [link](javascript:alert(1)) # heading"


def needs(*packages):
    for name in packages:
        pytest.importorskip(name)


class Store:
    """Returns every chunk, in order, whatever is asked."""

    def __init__(self, texts, source="/home/someone/corpus/doc{}.txt"):
        self.texts, self.source = texts, source

    def similarity_search_with_score(self, query, k=4, **kwargs):
        return [(Document(page_content=text, metadata={
            "chunk_id": str(i), "source": self.source.format(i), "title": f"Title {i}",
            "start_index": 0, "strategy": "recursive"}), 0.9 - i / 10)
            for i, text in enumerate(self.texts)][:k]


@pytest.fixture
def here(tmp_path, monkeypatch):
    """A working directory with no .env, no real key and no requirement for index packages."""
    monkeypatch.chdir(tmp_path)
    for name in ("PINECONE_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "LANGFUSE_SECRET_KEY",
                 "LANGFUSE_PUBLIC_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [], "chroma": []})
    if find_spec("streamlit"):
        import streamlit

        streamlit.cache_resource.clear()
    return tmp_path


@pytest.fixture
def backend(here, monkeypatch):
    """Keys, a fake store behind the real ``open_store``, and a fake model in place of Gemini."""
    needs("langchain_google_genai")
    from test_generate import fake, reply

    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    monkeypatch.setenv("PINECONE_API_KEY", PINECONE_KEY)
    found = SimpleNamespace(store=Store(["Alpha passage.", "Beta passage."]), opened=0, models=0,
                            reply=reply, llm=fake(reply("Beta says so [2].", [2])))

    def embedder(cfg):
        found.models += 1
        return SimpleNamespace(embed_query=lambda text: [1.0], embed_documents=lambda t: [[1.0]])

    def read(cfg, namespace):
        stores.build_embedder(cfg.embedding)  # as the real readers do
        found.opened += 1
        return found.store

    monkeypatch.setitem(EMBEDDERS, "huggingface", embedder)
    monkeypatch.setitem(stores.STORE_READERS, "pinecone", read)
    monkeypatch.setattr(query_graph, "build_llm", lambda settings: found.llm)
    return found


BLOCKS = ("embedding: {provider: huggingface, model: test/fake}\n"
          "vector_store: {provider: pinecone}\n")
LLM = "llm: {model: fake-gemini}\n"


def config_file(folder, extra=BLOCKS + LLM, name="c.yaml", output="data"):
    path = folder / name
    path.write_text(f"output_dir: ./{output}\n{extra}", encoding="utf-8")
    return path


def page(monkeypatch, config, **options):
    needs("streamlit")
    from streamlit.testing.v1 import AppTest

    options = {"config": str(config), "set": [], "strategy": None, "search": None,
               "rerank": None, "update_configs": [str(config)], **options}
    monkeypatch.setattr(sys, "argv", [str(APP), json.dumps(options)])
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def shown(at):
    """All the text on the page, whatever element holds it."""
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "text", "code", "info",
                 "warning", "error", "success"):
        parts += [str(element.value) for element in getattr(at, kind)]
    parts += [frame.value.to_string() for frame in at.dataframe]
    return "\n".join(parts)


def rich(at):
    """Only the elements that interpret Markdown."""
    parts = []
    for kind in ("title", "header", "subheader", "markdown", "caption", "info", "warning",
                 "error", "success"):
        parts += [str(element.value) for element in getattr(at, kind)]
    parts += [element.label for element in at.expander] + [b.label for b in at.button]
    return "\n".join(parts)


def ask(at, question):
    at.text_input(key="question").input(question)
    at.button(key="ask").click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def saved_file(folder, **change):
    example = {
        "question": "What is kept?", "setup": {"mode": "hybrid", "rerank": None,
                                              "strategy": "recursive"},
        "model": "saved-model", "date": "2026-12-20", "answer": "Saved words [1].",
        "refused": False, "showcase": False, "citations": [1],
        "passages": [{"n": 1, "title": "Saved title", "source": "saved.txt",
                      "text": "Saved passage " + HTML, "cited": True}], **change}
    path = folder / data.EXAMPLES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"saved_at": "2026-12-20", "showcase_note": "",
                                "examples": [example]}), encoding="utf-8")
    return path


# Asking


def test_tabs_and_a_cited_answer(here, backend, monkeypatch):
    at = page(monkeypatch, config_file(here))
    assert [tab.label for tab in at.tabs] == ["Ask", "Compare", "Results", "Update"]
    assert backend.llm.prompts == [] and backend.opened == 0
    ask(at, "what is beta?")
    text = shown(at)
    assert "Beta says so [2]." in text and "Beta passage." in text and "Title 1" in text
    assert "/home/someone/corpus/doc1.txt" in text and "Alpha passage." not in text
    assert [e.label for e in at.expander] == ["Passage [2]"]
    assert "299 of 300" in text
    assert len(backend.llm.prompts) == 1


def test_rerun_never_sends_again(here, backend, monkeypatch):
    needs("rank_bm25")
    at = ask(page(monkeypatch, config_file(here)), "what is beta?")
    at.run()
    at.radio(key="mode").set_value("hybrid").run()
    at.text_input(key="question").input("another one").run()
    at.radio(key="mode").set_value("dense").run()
    assert len(backend.llm.prompts) == 1
    assert "Beta says so [2]." in shown(at)  # the answer stays on the page
    at.button(key="ask").click().run()
    assert len(backend.llm.prompts) == 2


def test_setup_can_be_chosen(here, backend, monkeypatch):
    needs("rank_bm25")
    (here / "data").mkdir()
    (here / "data" / "chunks.jsonl").write_text(json.dumps({
        "page_content": "Keyword passage about beta.",
        "metadata": {"source": "k.txt", "strategy": "recursive", "start_index": 0,
                     "chunk_id": "k", "title": "K"}}) + "\n", encoding="utf-8")
    at = page(monkeypatch, config_file(here), search="hybrid", rerank=False)
    assert at.radio(key="mode").value == "hybrid" and at.checkbox(key="rerank").value is False
    ask(at, "beta?")
    assert "hybrid" in shown(at)


def test_uncited_answer_has_a_note(here, backend, monkeypatch):
    backend.llm.replies = [backend.reply("It just is.", [])]
    at = ask(page(monkeypatch, config_file(here)), "why?")
    assert "cites none of the sources" in shown(at) and not at.expander


def test_refusal(here, backend, monkeypatch):
    backend.llm.replies = [backend.reply("Not in the sources.", [])]
    at = ask(page(monkeypatch, config_file(here)), "why?")
    assert "not in the sources" in shown(at) and "cites none" not in shown(at)


def test_live_question_respects_cap(here, backend, monkeypatch):
    config = config_file(here, BLOCKS + "llm: {model: fake-gemini, daily_request_cap: 1}\n")
    at = ask(page(monkeypatch, config), "first?")
    text = shown(at)
    assert "0 of 1" in text and "daily request cap" in text
    assert at.button(key="ask").disabled
    assert len(backend.llm.prompts) == 1


def test_cap_reached_while_asking(here, backend, monkeypatch):
    config = config_file(here, BLOCKS + "llm: {model: fake-gemini, daily_request_cap: 1}\n")
    at = page(monkeypatch, config)
    UsageLog(here / "data" / "usage.jsonl", 1).check()  # used up after the page was drawn
    ask(at, "too late?")
    assert "daily request cap" in shown(at) and backend.llm.prompts == []


def test_api_error_is_scrubbed(here, backend, monkeypatch):
    backend.llm.replies = [RuntimeError(f"rejected {GOOGLE_KEY}")]
    at = ask(page(monkeypatch, config_file(here)), "q?")
    text = shown(at)
    assert "[masked]" in text and GOOGLE_KEY not in text and "Traceback" not in text


def test_unexpected_error_is_scrubbed(here, backend, monkeypatch):
    def fail(cfg, namespace):
        raise RuntimeError(f"**boom** {PINECONE_KEY}")

    monkeypatch.setitem(stores.STORE_READERS, "pinecone", fail)
    at = ask(page(monkeypatch, config_file(here)), "q?")
    assert "[masked]" in shown(at) and PINECONE_KEY not in shown(at)
    assert "boom" not in rich(at)


def test_no_index_yet(here, backend, monkeypatch):
    def missing(cfg, namespace):
        raise stores._not_indexed("there is no index 'ragpipe'")

    monkeypatch.setitem(stores.STORE_READERS, "pinecone", missing)
    at = page(monkeypatch, config_file(here))
    assert "ragpipe run -c" in shown(at)
    ask(at, "q?")
    assert "there is no index" in shown(at) and backend.llm.prompts == []


def test_old_index_is_a_message(here, backend, monkeypatch):
    titles = BLOCKS + LLM + "chunking: {strategy: small_to_big, title_in_chunks: true}\n"
    at = ask(page(monkeypatch, config_file(here, titles)), "what is beta?")
    assert "This index was built without titles" in shown(at) and backend.llm.prompts == []
    at.text_input(key="compare_question").input("beta?")
    at.button(key="compare").click().run()
    assert not at.exception and shown(at).count("This index was built without titles") >= 2


def test_tracing_is_used_and_cannot_break_the_page(here, backend, monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-fake-000000")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-fake-000000")
    from ragpipe import observability

    def fail(settings):
        raise ConnectionError("unreachable")

    observability.reset_warnings()
    monkeypatch.setattr(observability, "_connect", fail)
    config = config_file(here, BLOCKS + LLM + "observability: {environment: test}\n")
    at = ask(page(monkeypatch, config), "q?")
    assert "Beta says so" in shown(at)


# Untrusted text


def test_passage_shown_as_plain_text(here, backend, monkeypatch):
    backend.store = Store([HTML], source="javascript:alert({})")
    backend.llm.replies = [backend.reply(HTML + " [1]", [1])]
    at = ask(page(monkeypatch, config_file(here)), HTML)
    assert any(HTML in str(element.value) for element in at.text)
    for marker in ("<script>", "**bold**", "](javascript", "javascript:alert"):
        assert marker not in rich(at), marker
    assert not at.get("link_button")


def test_web_source_gets_a_link(here, backend, monkeypatch):
    backend.store = Store(["Web passage."], source="https://example.org/page{}")
    backend.llm.replies = [backend.reply("Yes [1].", [1])]
    at = ask(page(monkeypatch, config_file(here)), "q?")
    assert [link.proto.url for link in at.get("link_button")] == ["https://example.org/page0"]


# Missing things


def test_missing_keys(here, backend, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    monkeypatch.delenv("PINECONE_API_KEY")
    saved_file(here)
    write_report(here / "data", "retrieval")
    at = page(monkeypatch, config_file(here))
    text = shown(at)
    assert at.button(key="ask").disabled and "GOOGLE_API_KEY" in text
    assert at.button(key="compare").disabled and "PINECONE_API_KEY" in text
    at.button(key="example_0").click().run()
    assert "Saved words [1]." in shown(at)
    assert at.dataframe and backend.llm.prompts == []


@pytest.mark.parametrize("blocks,message", [
    ("", "embedding and vector_store"), (BLOCKS, "Type a Gemini model name")])
def test_page_renders_with_blocks_missing(here, monkeypatch, blocks, message):
    at = page(monkeypatch, config_file(here, blocks))
    assert message in shown(at) and at.button(key="ask").disabled
    assert "ragpipe eval retrieval" in shown(at) and "--save-examples" in shown(at)
    assert at.button(key="update_0") is not None


def test_page_renders_without_index_extras(here, monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", PINECONE_KEY)
    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    monkeypatch.setattr(stores, "_PACKAGES", {"pinecone": [("not_a_package", "index")]})
    at = page(monkeypatch, config_file(here))
    assert "pip install -e '.[index]'" in shown(at)
    assert at.button(key="ask").disabled and at.button(key="compare").disabled
    assert at.button(key="update_0").disabled


def test_broken_config_is_a_message(here, monkeypatch):
    path = here / "bad.yaml"
    path.write_text("nonsense: 1\n", encoding="utf-8")
    at = page(monkeypatch, path)
    assert "nonsense" in shown(at)


def test_damaged_examples_file_is_a_message(here, monkeypatch):
    saved_file(here).write_text('{"examples": [1]}', encoding="utf-8")
    at = page(monkeypatch, config_file(here))
    assert "damaged" in shown(at)


def test_example_uses_saved_answer(here, backend, monkeypatch):
    saved_file(here)
    at = page(monkeypatch, config_file(here))
    at.button(key="example_0").click().run()
    text = shown(at)
    assert "Saved words [1]." in text and "saved-model" in text and "2026-12-20" in text
    assert "Saved passage" in text and "<script>" not in rich(at)
    assert backend.llm.prompts == [] and backend.opened == 0
    assert not (here / "data" / "usage.jsonl").exists()


# Compare


def test_compare_has_four_setups(here):
    needs("rank_bm25")
    (here / "data").mkdir()
    (here / "data" / "chunks.jsonl").write_text(json.dumps({
        "page_content": "beta words", "metadata": {
            "source": "k.txt", "strategy": "recursive", "start_index": 0, "chunk_id": "k",
            "title": "K"}}) + "\n", encoding="utf-8")
    cfg = load_config(config_file(here))

    class Reversed:
        loads = 0

        def rerank(self, question, docs):
            return [(doc, -float(n)) for n, doc in enumerate(reversed(docs))]

    from ragpipe.query.retrieve import Searcher

    reranker = Reversed()

    def make(config, store):
        searcher = Searcher(config, store)
        searcher._reranker = reranker
        return searcher

    found = data.compare("beta?", cfg, Store(["a", "b"]), make_searcher=make)
    assert list(found) == ["dense", "dense+rerank", "hybrid", "hybrid+rerank"]
    assert [s.text for s in found["dense"]] == ["a", "b"]
    assert [s.text for s in found["dense+rerank"]] == ["b", "a"]
    assert "beta words" in [s.text for s in found["hybrid"]]
    assert cfg.retrieval.mode == "dense" and cfg.retrieval.rerank is None  # not changed


def test_compare_tab(here, backend, monkeypatch):
    needs("rank_bm25")
    monkeypatch.setattr(data, "_installed", lambda name: name != "sentence_transformers")
    at = page(monkeypatch, config_file(here))
    at.text_input(key="compare_question").input("beta?")
    at.button(key="compare").click().run()
    text = shown(at)
    assert not at.exception and backend.llm.prompts == []
    assert "similarity" in text and "not comparable between setups" in text
    assert "dense+rerank" in text and "pip install -e '.[index]'" in text
    # hybrid has no chunks.jsonl here: its own message, and dense still works
    assert "Alpha passage." in text and "chunks.jsonl" in text


def test_missing_extra_disables_only_its_setups(monkeypatch):
    monkeypatch.setattr(data, "_installed", lambda name: name != "rank_bm25")
    assert data.setup_problem("dense") is None and data.setup_problem("dense+rerank") is None
    assert "rank_bm25" in data.setup_problem("hybrid")
    assert "rank_bm25" in data.setup_problem("hybrid+rerank")


# The model name


MODELS_PAGE = "https://ai.google.dev/gemini-api/docs/models"


@pytest.fixture
def built(backend, monkeypatch):
    """The settings every chat model was built from; the fake takes the model's name."""
    settings = []

    def build(llm):
        settings.append(llm)
        backend.llm.model = llm.model
        return backend.llm

    monkeypatch.setattr(query_graph, "build_llm", build)
    return settings


def used(folder):
    path = folder / "data" / "usage.jsonl"
    return [json.loads(line)["model"] for line in path.read_text().splitlines()] \
        if path.exists() else []


def enter(at, model):
    at.text_input(key="model").input(model).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.mark.parametrize("extra,overrides,start", [
    (BLOCKS + LLM, [], "fake-gemini"),
    (BLOCKS + LLM, ["llm.model=from-set"], "from-set"),
    (BLOCKS, ["llm.model=from-set"], "from-set"),
    (BLOCKS, [], ""),
])
def test_model_field_starts_from_the_config(here, backend, monkeypatch, extra, overrides, start):
    at = page(monkeypatch, config_file(here, extra), set=overrides)
    field = at.text_input(key="model")
    assert field.label == "Gemini model" and field.value == start
    ask_fields = [t.key for t in at.tabs[0].text_input]
    assert ask_fields.index("model") < ask_fields.index("question")


def test_model_typed_without_an_llm_block(here, backend, built, monkeypatch):
    at = page(monkeypatch, config_file(here, BLOCKS))
    assert at.button(key="ask").disabled and MODELS_PAGE in shown(at)
    assert "Type a Gemini model name" in shown(at)
    assert "300 of 300" in shown(at)
    assert built == [] and backend.llm.prompts == []
    enter(at, "my-model")
    assert not at.button(key="ask").disabled and MODELS_PAGE not in shown(at)
    assert built == [] and used(here) == []  # typing sends nothing
    ask(at, "what is beta?")
    assert built == [LLMConfig(model="my-model")]
    assert used(here) == ["my-model"] and "299 of 300" in shown(at)
    assert "Model: my-model" in shown(at)


def test_emptied_field_turns_ask_off(here, backend, built, monkeypatch):
    at = enter(page(monkeypatch, config_file(here)), "   ")
    assert at.button(key="ask").disabled and MODELS_PAGE in shown(at)
    assert built == []


def test_default_cap_without_an_llm_block(here, backend, built, monkeypatch):
    log = UsageLog(here / "data" / "usage.jsonl", 300)
    for _ in range(300):
        log.check("earlier")
    at = enter(page(monkeypatch, config_file(here, BLOCKS)), "my-model")
    assert "0 of 300" in shown(at) and "daily request cap" in shown(at)
    assert at.button(key="ask").disabled
    assert built == [] and backend.llm.prompts == []


def test_other_llm_settings_are_kept(here, backend, built, monkeypatch):
    config = config_file(here, BLOCKS + "llm: {model: first, temperature: 0.7, "
                                        "daily_request_cap: 7, max_retries: 0}\n")
    ask(enter(page(monkeypatch, config), "second"), "q?")
    assert built == [LLMConfig(model="second", temperature=0.7, daily_request_cap=7,
                               max_retries=0)]


@pytest.mark.parametrize("typed,sent", [
    ("  spaced-model-1.5_x \t", "spaced-model-1.5_x"),
    ("models/prefixed-model", "prefixed-model"),
    (" models/prefixed-model ", "prefixed-model"),
])
def test_model_name_is_tidied(here, backend, built, monkeypatch, typed, sent):
    at = ask(enter(page(monkeypatch, config_file(here, BLOCKS)), typed), "q?")
    assert [s.model for s in built] == [sent] and used(here) == [sent]
    assert f"Model: {sent}" in shown(at)


@pytest.mark.parametrize("typed", [
    "two words", "a/b", "tunedModels/x", "models/", "models/models/x", "x?key=1", "x&y",
    "x#y", "..", "a..b", "x:generateContent", "50%", "m\u00f6del", "a\nb", "-x",
    "**bold**", GOOGLE_KEY, f"models/{PINECONE_KEY}"])
def test_bad_model_name_is_refused(here, backend, built, monkeypatch, typed):
    at = enter(page(monkeypatch, config_file(here, BLOCKS)), typed)
    assert at.button(key="ask").disabled and "Not a Gemini model name" in shown(at)
    assert "**bold**" not in rich(at) and GOOGLE_KEY not in rich(at)
    assert built == [] and backend.llm.prompts == [] and used(here) == []


def test_bad_name_typed_just_before_the_click_is_not_sent(here, backend, built, monkeypatch):
    at = page(monkeypatch, config_file(here))
    at.text_input(key="question").input("q?")
    at.text_input(key="model").input("two words")
    at.button(key="ask").click().run()  # one run: the button was still on when clicked
    assert not at.exception and built == [] and used(here) == []


def test_an_answer_keeps_its_model(here, backend, built, monkeypatch):
    needs("rank_bm25")
    config = config_file(here)
    before = config.read_bytes()
    at = ask(enter(page(monkeypatch, config), "model-a"), "q?")
    enter(at, "model-b")
    at.radio(key="mode").set_value("hybrid").run()
    at.radio(key="mode").set_value("dense").run()
    at.text_input(key="compare_question").input("beta?")
    at.button(key="compare").click().run()
    assert at.text_input(key="model").value == "model-b"
    assert "Model: model-a" in shown(at) and "Model: model-b" not in shown(at)
    assert [s.model for s in built] == ["model-a"] and len(backend.llm.prompts) == 1
    # its own for each browser session, and in no file of the settings
    assert page(monkeypatch, config).text_input(key="model").value == "fake-gemini"
    assert config.read_bytes() == before
    assert not [p for p in here.rglob("*") if p.is_file() and b"model-b" in p.read_bytes()]


def test_unknown_model_then_a_corrected_name(here, backend, built, monkeypatch):
    backend.llm.replies = [RuntimeError(f"404 models/no-such is not found {GOOGLE_KEY}"),
                           backend.reply("Beta says so [2].", [2])]
    at = ask(enter(page(monkeypatch, config_file(here, BLOCKS)), "no-such"), "q?")
    text = shown(at)
    assert "404 models/no-such is not found [masked]" in text and GOOGLE_KEY not in text
    assert "Model: no-such" in text and "Traceback" not in text
    ask(enter(at, "right-one"), "q?")
    assert "Beta says so [2]." in shown(at) and "Model: right-one" in shown(at)
    assert used(here) == ["no-such", "right-one"]


@pytest.mark.parametrize("compare_first", [True, False])
@pytest.mark.parametrize("llm,cap", [("", 300), ("llm: {model: from-config, "
                                                 "daily_request_cap: 9}\n", 9)])
def test_another_model_loads_nothing_again(here, backend, built, monkeypatch, llm, cap,
                                           compare_first):
    needs("rank_bm25")
    from ragpipe.query.keyword import KeywordIndex
    from ragpipe.query.rerank import Reranker

    (here / "data").mkdir()
    (here / "data" / "chunks.jsonl").write_text(json.dumps({
        "page_content": "Keyword passage about beta.",
        "metadata": {"source": "k.txt", "strategy": "recursive", "start_index": 0,
                     "chunk_id": "k", "title": "K"}}) + "\n", encoding="utf-8")
    loads = SimpleNamespace(keywords=0, rerankers=0)
    read, start = KeywordIndex.from_dir, Reranker.__init__

    def from_dir(*args):
        loads.keywords += 1
        return read(*args)

    def init(self, settings):
        loads.rerankers += 1
        start(self, settings)

    monkeypatch.setattr(KeywordIndex, "from_dir", from_dir)
    monkeypatch.setattr(Reranker, "__init__", init)
    monkeypatch.setattr(Reranker, "load", lambda self: None)
    monkeypatch.setattr(Reranker, "rerank",
                        lambda self, question, docs: [(doc, -n) for n, doc in enumerate(docs)])
    monkeypatch.setattr(data, "_installed", lambda name: True)
    at = page(monkeypatch, config_file(here, BLOCKS + llm), search="hybrid", rerank=True)
    once = None
    if compare_first:
        at.text_input(key="compare_question").input("beta?")
        at.button(key="compare").click().run()
        # one keyword index for hybrid and one for hybrid+rerank
        once = (backend.opened, backend.models, loads.keywords, loads.rerankers)
        assert once == (1, 1, 2, 1) and built == []
    for number, model in enumerate(("model-a", "model-b"), 1):
        ask(enter(at, model), "beta?")
        assert f"Model: {model}" in shown(at) and f"{cap - number} of {cap}" in shown(at)
        assert not [e for e in at.error]
        once = once or (backend.opened, backend.models, loads.keywords, loads.rerankers)
        assert (backend.opened, backend.models, loads.keywords, loads.rerankers) == once
    assert [s.model for s in built] == ["model-a", "model-b"]
    assert [s.daily_request_cap for s in built] == [cap, cap]
    assert used(here) == ["model-a", "model-b"]
    assert len(backend.llm.prompts) == 2 and "Keyword passage" in str(backend.llm.prompts)


def test_shown_commands_name_a_model_when_the_config_has_none(here, backend, monkeypatch):
    at = enter(page(monkeypatch, config_file(here, BLOCKS)), "typed-model")
    for command in ("--save-examples", "eval answers"):
        [line] = [c.value for c in at.code if command in c.value]
        assert "--set llm.model=<a-gemini-model-name>" in line
    at = page(monkeypatch, config_file(here))
    [line] = [c.value for c in at.code if "--save-examples" in c.value]
    assert "llm.model" not in line


# Reports


def report(kind, *, mode="dense", reranker=None, created="2026-12-20T10:00:00+00:00",
           hits=(1.0, 0.0), strategy="recursive", size=800, ids=None):
    ids = ids or [f"q{n}" for n in range(len(hits))]
    chunking = {"strategy": strategy, "length_fn": "chars", "params": {"chunk_size": size}}
    questions = [{"id": i, "benchmark": "b", "question": f"question {i}?",
                  "scores": {"recall": h, "precision": h, "hit": h, "mrr": h}, "error": None}
                 for i, h in zip(ids, hits)]
    common = {"created_at": created, "chunking": chunking, "search_mode": mode,
              "reranker": reranker, "questions": questions, "benchmarks": ["b"],
              "retrieval": {"k": 20, "max_sources": 5, "filter": {}}}
    if kind == "retrieval":
        mean = sum(hits) / len(hits)
        return {**common, "items": len(hits), "averages": {
            "overall": dict.fromkeys(("recall", "precision", "hit", "mrr"), mean)}}
    return {**common, "kind": "answers", "answer_model": "m", "judge_model": "m",
            "counts": {"selected": len(hits), "scored": len(hits), "failed": 0},
            "complete": True,
            "averages": {"overall": {"faithful": {"value": None, "items": 0},
                                     "correctness": {"value": 1.5, "items": 2}}}}


def write_report(out, kind="retrieval", name=None, **settings):
    folder = Path(out) / "eval"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = name or f"{len(list(folder.iterdir()))}"
    path = folder / f"{kind}-{stamp}.json"
    path.write_text(json.dumps(report(kind, **settings)), encoding="utf-8")
    return path


def test_load_reports_newest_per_setup(tmp_path):
    folder = tmp_path / "eval"
    write_report(tmp_path, hits=(0.0, 0.0), created="2026-12-19T00:00:00+00:00")
    write_report(tmp_path, hits=(1.0, 1.0), created="2026-12-21T00:00:00+00:00")
    write_report(tmp_path, mode="hybrid")
    write_report(tmp_path, reranker="mini")
    write_report(tmp_path, strategy="small_to_big")
    write_report(tmp_path, size=400)
    write_report(tmp_path, "answers")
    (folder / "retrieval-broken.json").write_text("{", encoding="utf-8")
    (folder / "retrieval-list.json").write_text("[1]", encoding="utf-8")
    (folder / "retrieval-shape.json").write_text('{"created_at": "x"}', encoding="utf-8")
    (folder / "answers-binary.json").write_bytes(b"\xff\xfe")
    (folder / "review-1.json").write_text(json.dumps(report("retrieval")), encoding="utf-8")
    (folder / "retrieval-other.json").write_text(
        json.dumps({**report("retrieval"), "kind": "review"}), encoding="utf-8")
    found = data.load_reports(folder)
    assert sorted(r["kind"] for r in found) == ["answers"] + ["retrieval"] * 5
    [dense] = [r for r in found if r["kind"] == "retrieval" and r["search_mode"] == "dense"
               and not r["reranker"] and r["chunking"]["strategy"] == "recursive"
               and r["chunking"]["params"]["chunk_size"] == 800]
    assert dense["averages"]["overall"]["hit"] == 1.0
    assert data.load_reports(tmp_path / "none") == []


def test_a_report_without_title_in_chunks_is_the_setup_with_it_off(tmp_path):
    for n, extra in enumerate([{}, {"title_in_chunks": False}, {"title_in_chunks": True}]):
        made = report("retrieval", created=f"2026-12-2{n}T00:00:00+00:00")
        made["chunking"].update(extra)
        (tmp_path / "eval").mkdir(exist_ok=True)
        (tmp_path / "eval" / f"retrieval-{n}.json").write_text(json.dumps(made), encoding="utf-8")
    kept = data.load_reports(tmp_path / "eval")
    assert [r["chunking"].get("title_in_chunks") for r in kept] == [False, True]


def test_rows_show_counts_dashes_and_what_cannot_be_compared(tmp_path):
    write_report(tmp_path)
    write_report(tmp_path, mode="hybrid", hits=(1.0,))
    write_report(tmp_path, reranker="mini", hits=(1.0, 1.0), ids=["x", "y"],
                 created="2026-12-19T00:00:00+00:00")
    write_report(tmp_path, "answers")
    found = data.load_reports(tmp_path / "eval")
    rows = {row["search"]: row for row in data.report_rows(found, "retrieval")}
    assert rows["dense"]["comparable"] == "yes" and rows["dense"]["questions"] == 2
    assert rows["hybrid"]["comparable"].startswith("no") and rows["hybrid"]["questions"] == 1
    assert rows["dense + mini"]["comparable"].startswith("no")
    [row] = data.report_rows(found, "answers")
    assert row["faithful"] == "— (0)" and row["correctness"] == "1.500 (2)"


def test_reports_from_all_output_folders(here, monkeypatch):
    write_report(here / "data" / "legalbench")
    write_report(here / "data" / "legalbench_recursive", strategy="small_to_big")
    at = page(monkeypatch, config_file(here, output="data/legalbench"))
    assert len(at.dataframe[0].value) == 2
    assert "legalbench_recursive" in shown(at)


def test_results_tab_with_judge_review_files(here, monkeypatch):
    """A report records its observability settings, and ``eval review`` keeps a
    ``.reviews.jsonl`` file beside it."""
    path = write_report(here / "data", "answers")
    saved = {**json.loads(path.read_text(encoding="utf-8")),
             "observability": {"provider": "langfuse", "environment": "test",
                               "capture_content": True}}
    path.write_text(json.dumps(saved), encoding="utf-8")
    path.with_suffix(".reviews.jsonl").write_text(json.dumps({
        "item_id": "q0", "faithful": True, "correctness": 2, "note": "", "report": "f",
        "reviewed_at": "2026-12-22T00:00:00+00:00"}) + "\n", encoding="utf-8")
    [found] = data.load_reports(path.parent)
    assert found["path"] == str(path) and found["observability"] == saved["observability"]
    at = page(monkeypatch, config_file(here))
    assert len(at.dataframe) == 1 and len(at.dataframe[0].value) == 1
    assert not at.exception and not at.error


def test_showcase():
    dense = report("retrieval", hits=(0.0, 1.0, 0.0, 0.0, 0.5))
    other = report("retrieval", mode="hybrid", hits=(1.0, 1.0, 0.0, 1.0, 1.0))
    assert data.showcase(dense, other) == ["q0", "q3"]
    assert data.showcase(dense, report("retrieval", hits=(1.0,), ids=["zz"])) == []


def test_no_reports_yet(here, monkeypatch):
    at = page(monkeypatch, config_file(here))
    text = shown(at)
    assert "No reports yet" in text and "ragpipe eval retrieval -c" in text
    assert "ragpipe eval answers -c" in text and not at.dataframe


# Saving example answers


@pytest.fixture
def examples(here, backend):
    """A config whose evaluation block has six labelled questions on the two passages."""
    corpus = here / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Alpha passage.", encoding="utf-8")
    (here / "bench.json").write_text(json.dumps({"tests": [
        {"query": f"labelled question {n}?",
         "snippets": [{"file_path": "a.txt", "span": [0, 5], "answer": "Alpha"}]}
        for n in range(6)]}), encoding="utf-8")
    (here / "data").mkdir()
    (here / "data" / "documents.jsonl").write_text(json.dumps({
        "page_content": "Alpha passage.",
        "metadata": {"source": str(corpus.resolve() / "a.txt"),
                     "content_hash": content_hash("Alpha passage."), "source_type": "txt"}}) + "\n", encoding="utf-8")
    backend.config = config_file(
        here, BLOCKS + LLM + "evaluation: {benchmarks: [./bench.json], corpus_root: ./corpus}\n")
    return backend


def save(examples, *extra):
    return runner.invoke(app, ["demo", "-c", str(examples.config), "--save-examples", *extra])


def test_save_examples(here, examples, monkeypatch):
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("the page was started"))
    r = save(examples)
    assert r.exit_code == 0, r.output
    assert r.output.index("5 Gemini requests") < r.output.index("saved")
    saved = json.loads((here / data.EXAMPLES_FILE).read_text(encoding="utf-8"))
    assert len(saved["examples"]) == len(examples.llm.prompts) == 5
    first = saved["examples"][0]
    assert first["question"].startswith("labelled question") and first["model"] == "fake-gemini"
    assert first["answer"] == "Beta says so [2]." and first["citations"] == [2]
    assert first["passages"][1]["source"] == "doc1.txt" and first["passages"][1]["cited"]
    assert first["setup"] == {"mode": "dense", "rerank": None, "strategy": "recursive"}
    assert "/home/someone" not in json.dumps(saved)
    assert datetime.fromisoformat(first["date"]).date() == datetime.now(timezone.utc).date()
    assert "No retrieval report" in saved["showcase_note"]
    assert data.load_examples(here / data.EXAMPLES_FILE) == saved


@pytest.mark.parametrize("older", [False, True])  # older: written before title_in_chunks
def test_save_examples_takes_one_from_showcase(here, examples, older):
    needs("rank_bm25")
    (here / "data" / "chunks.jsonl").write_text(json.dumps({
        "page_content": "Alpha passage.", "metadata": {
            "source": "k.txt", "strategy": "recursive", "start_index": 0, "chunk_id": "k",
            "title": "K"}}) + "\n", encoding="utf-8")
    cfg = load_config(examples.config)
    chunking = cfg.chunking.model_dump(mode="json")
    from ragpipe.evaluation.legalbench import load_items

    items = load_items(cfg)[0]
    ids = [item.id for item in items]
    for mode, hits in (("dense", (0, 1, 1, 1, 1, 1)), ("hybrid", (1, 1, 1, 1, 1, 1))):
        made = report("retrieval", mode=mode, hits=[float(h) for h in hits], ids=ids)
        made["chunking"] = dict(chunking)
        if older:
            del made["chunking"]["title_in_chunks"]
        folder = here / "data" / "eval"
        folder.mkdir(exist_ok=True)
        (folder / f"retrieval-{mode}.json").write_text(json.dumps(made), encoding="utf-8")
    r = save(examples)
    assert r.exit_code == 0, r.output
    saved = json.loads((here / data.EXAMPLES_FILE).read_text(encoding="utf-8"))
    first = saved["examples"][0]
    assert first["showcase"] and first["question"] == items[0].question
    assert first["setup"]["mode"] == "hybrid"
    assert [e["showcase"] for e in saved["examples"]].count(True) == 1
    assert len({e["question"] for e in saved["examples"]}) == 5


def test_save_examples_never_writes_a_partial_file(here, examples):
    path = saved_file(here)
    before = path.read_bytes()
    examples.llm.replies = [examples.reply(), examples.reply(), RuntimeError("down " + GOOGLE_KEY)]
    r = save(examples)
    assert r.exit_code == 1 and path.read_bytes() == before, r.output
    assert GOOGLE_KEY not in r.output and "Traceback" not in r.output
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_save_examples_obeys_the_cap(here, examples):
    r = save(examples, "--set", "llm.daily_request_cap=4")
    assert r.exit_code == 1 and "4 remain" in r.output, r.output
    assert examples.llm.prompts == [] and not (here / data.EXAMPLES_FILE).exists()


def test_save_examples_with_given_questions(here, backend):
    r = runner.invoke(app, ["demo", "-c", str(config_file(here)), "--save-examples",
                            "--question", "one?", "--question", "two?"])
    assert r.exit_code == 0 and "2 Gemini requests" in r.output, r.output
    r = runner.invoke(app, ["demo", "-c", str(config_file(here)), "--save-examples"])
    assert r.exit_code == 2 and "--question" in r.output, r.output


# The command


@pytest.fixture
def launched(here, monkeypatch):
    needs("streamlit")
    calls = []
    monkeypatch.setattr(os, "execv", lambda program, args: calls.append((program, args)))
    return calls


def test_demo_command_serves_localhost_only(here, launched):
    config = str(config_file(here))
    other = str(config_file(here, name="w.yaml", output="w"))
    r = runner.invoke(app, ["demo", "-c", config, "--update-config", other, "--set",
                            "llm.model=chosen", "--strategy", "small_to_big", "--search",
                            "hybrid", "--rerank", "--port", "8765"])
    assert r.exit_code == 0, r.output
    [(program, args)] = launched
    assert program == sys.executable and args[:5] == [program, "-P", "-m", "streamlit", "run"]
    assert args[5] == str(APP)
    for flag in ("--server.address=127.0.0.1", "--browser.gatherUsageStats=false",
                 "--server.headless=true", "--client.showErrorDetails=none",
                 "--server.port=8765"):
        assert flag in args[:args.index("--")]
    assert json.loads(args[-1]) == {
        "config": config, "set": ["llm.model=chosen"], "strategy": "small_to_big",
        "search": "hybrid", "rerank": True, "update_configs": [other]}


def test_update_config_defaults_to_config(here, launched):
    config = str(config_file(here))
    assert runner.invoke(app, ["demo", "-c", config]).exit_code == 0
    args = launched[0][1]
    assert json.loads(args[-1])["update_configs"] == [config]
    assert not any(a.startswith("--server.port") for a in args)


@pytest.mark.parametrize("args,message", [
    (["-c", "absent.yaml"], "absent.yaml"),
    (["-c", "bad.yaml"], "Invalid config"),
    (["-c", "c.yaml", "--update-config", "bad.yaml"], "Invalid config"),
    (["-c", "c.yaml", "--set", "retrieval.k=0"], "Invalid config"),
    (["-c", "c.yaml", "--port", "70000"], "65535"),
])
def test_demo_bad_config_exit_2(here, launched, args, message):
    config_file(here)
    (here / "bad.yaml").write_text("nonsense: 1\n", encoding="utf-8")
    r = runner.invoke(app, ["demo", *args])
    assert r.exit_code == 2 and message in r.output and "Traceback" not in r.output, r.output
    assert launched == []


def test_demo_without_streamlit_exit_2(here, monkeypatch):
    monkeypatch.setattr(data, "_installed", lambda name: name != "streamlit")
    monkeypatch.setattr(os, "execv", lambda *a: pytest.fail("the page was started"))
    r = runner.invoke(app, ["demo", "-c", str(config_file(here))])
    assert r.exit_code == 2 and "pip install -e '.[demo]'" in r.output, r.output


def test_streamlit_is_not_imported_elsewhere(here):
    code = ("import sys, ragpipe.demo, ragpipe.demo.data, ragpipe.cli\n"
            "from typer.testing import CliRunner\n"
            f"r = CliRunner().invoke(ragpipe.cli.app, ['ingest', '-c', r'{config_file(here)}'])\n"
            "assert r.exit_code == 0, r.output\n"
            "assert 'streamlit' not in sys.modules")
    done = subprocess.run([sys.executable, "-c", code], cwd=here, capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr


def test_server_answers_and_stops_on_ctrl_c(here):
    needs("streamlit")
    import httpx

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen(
        [sys.executable, "-m", "ragpipe.cli", "demo", "-c", str(config_file(here)), "--port",
         str(port)], cwd=here, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            assert process.poll() is None and time.monotonic() < deadline, "no server"
            try:
                if httpx.get(f"http://127.0.0.1:{port}/_stcore/health", trust_env=False).text == "ok":
                    break
            except httpx.TransportError:
                time.sleep(0.2)
        process.send_signal(signal.SIGINT)
        output, _ = process.communicate(timeout=30)
    finally:
        process.kill()
        process.wait()
    assert "Traceback" not in output, output
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))  # nothing is left listening
