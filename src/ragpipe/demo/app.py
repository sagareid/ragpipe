"""The demo page, run by ``ragpipe demo``.

Text from documents, titles, addresses, questions and model answers is untrusted: it is only
ever given to ``st.text``, ``st.code`` or a dataframe cell, which do not interpret it. Labels
and messages, which streamlit reads as Markdown, are fixed text and numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st
from dotenv import find_dotenv, load_dotenv

from ragpipe.config import Config, load_config
from ragpipe.demo import data
from ragpipe.demo.update import render_update_tab
from ragpipe.indexing.stores import check_index_ready
from ragpipe.observability import scrub, tracing
from ragpipe.query.generate import USAGE_FILE, AnswerError, check_ask_ready
from ragpipe.query.graph import ask
from ragpipe.query.rerank import Reranker
from ragpipe.query.retrieve import Searcher, check_question
from ragpipe.query.usage import UsageLog


def _error_text(exc: Exception) -> str:
    """Scrubbed. The type is named only for errors that were not expected."""
    if isinstance(exc, (AnswerError, ValueError, FileNotFoundError)):
        return scrub(str(exc))
    return scrub(f"{type(exc).__name__}: {exc}")


# Loaded once, and shared by every browser session


@st.cache_resource(show_spinner=False)
def _embedder(key: str, _settings, _build):
    return data.LockedEmbeddings(_build(_settings))


@st.cache_resource(show_spinner=False)
def _reranker(key: str, _settings):
    return Reranker(_settings)  # loads its model on first use


@st.cache_resource(show_spinner=False, max_entries=2)
def _store(key: str, stamp: tuple, _cfg: Config):
    """Reopened after an update; ``stamp`` changes then."""
    return data.open_shared_store(
        _cfg, lambda settings, build: _embedder(settings.model_dump_json(), settings, build))


@st.cache_resource(show_spinner=False, max_entries=8)
def _searcher(key: str, stamp: tuple, _cfg: Config) -> Searcher:
    """One per setup, with its keyword index, rebuilt after an update."""
    store_key = json.dumps([str(_cfg.output_dir), _cfg.chunking.strategy,
                            _cfg.model_dump(mode="json", include={"embedding", "vector_store"})])
    searcher = data.LockedSearcher(_cfg, _store(store_key, stamp, _cfg))
    if _cfg.retrieval.rerank is not None:
        settings = _cfg.retrieval.rerank
        searcher._reranker = _reranker(settings.model_dump_json(), settings)
    return searcher


def _shared_searcher(cfg: Config, stamp: tuple) -> Searcher:
    """Cached without the llm block, so that another model loads nothing again."""
    cfg = cfg.model_copy(update={"llm": None})
    return _searcher(cfg.model_dump_json(), stamp, cfg)


# Showing untrusted text


def _source(source: str) -> None:
    st.text(source)
    try:
        parts = urlsplit(source)
    except ValueError:
        return
    if parts.scheme.lower() in ("http", "https") and parts.netloc:
        st.link_button("Open source", source)


def _problems(title: str, problems: list[str]) -> None:
    if problems:
        st.warning(title)
        st.code("\n".join(problems), language=None, wrap_lines=True)


def _index_problems(cfg: Config) -> list[str]:
    try:
        check_index_ready(cfg)
    except Exception as exc:
        return [_error_text(exc)]
    return []


# Ask


def _ask_problems(cfg: Config) -> list[str]:
    """What stops a question, apart from the model's name."""
    problems = _index_problems(cfg)
    try:
        check_ask_ready(cfg)
    except Exception as exc:
        problems.append(_error_text(exc))
    return problems


def _answer(question: str, cfg: Config, stamp: tuple) -> dict:
    """One Gemini question to ``cfg.llm.model``. Calls nothing of streamlit's that could stop
    the script."""
    asked = {"question": question, "model": cfg.llm.model}
    setup = data.setup_name(cfg.retrieval.mode, cfg.retrieval.rerank is not None)
    try:
        check_question(question)
        check_ask_ready(cfg)
        check_index_ready(cfg)
        searcher = data.AskingSearcher(_shared_searcher(cfg, stamp), cfg)
        with tracing(cfg, "ragpipe ask", ["demo", "ask"]) as tracer:
            result = ask(question, cfg, callbacks=tracer.callbacks, searcher=searcher)
    except Exception as exc:
        return {**asked, "setup": setup, "error": _error_text(exc)}
    cited = [result.sources.index(source) + 1 for source in result.citations]
    return {**asked, "setup": setup, "answer": result.answer,
            "refused": result.refused, "citations": cited,
            "passages": [{"n": n, "title": s.title, "source": s.source, "text": s.text}
                         for n, s in enumerate(result.sources, 1)]}


def _show_answer(shown: dict) -> None:
    st.text(scrub(shown["answer"]))
    passages = {passage["n"]: passage for passage in shown["passages"]}
    if not passages:
        st.info("No passages found. Check retrieval.filter, and that the index is up to date.")
    elif not shown["refused"] and not shown["citations"]:
        st.warning("Note: this answer cites none of the sources, so it is not backed by them.")
    for number in shown["citations"]:
        if number in passages:
            with st.expander(f"Passage [{int(number)}]"):
                st.text(passages[number]["title"])
                _source(passages[number]["source"])
                st.text(passages[number]["text"])


def _queue(name: str, *keys: str) -> None:
    """A button's callback: the job is done once, by the run that follows the click."""
    st.session_state[name] = tuple(st.session_state[key] for key in keys)


def _model_option(cfg: Config) -> str:
    """What a command shown on the page needs when the config names no model."""
    return "" if cfg.llm else " --set llm.model=<a-gemini-model-name>"


def _ask_tab(cfg: Config, options: dict, stamp: tuple) -> None:
    modes = ["dense", "hybrid"]
    mode = st.radio("Search", modes, index=modes.index(cfg.retrieval.mode), key="mode",
                    horizontal=True)
    rerank = st.checkbox("Rerank the found chunks", value=cfg.retrieval.rerank is not None,
                         key="rerank")
    # Kept in the browser session only; it starts as the config or --set has it.
    st.session_state.setdefault("model", cfg.llm.model if cfg.llm else "")
    model = data.model_name(st.text_input("Gemini model", key="model"))
    if model == "":
        st.warning("Type a Gemini model name to ask. Google lists them in its "
                   f"[model list]({data.MODELS_URL}).")
    elif model is None:
        st.warning("Not a Gemini model name, so nothing can be sent. Use letters, digits, "
                   "dots, hyphens and underscores, with or without models/ in front, and see "
                   f"Google's [model list]({data.MODELS_URL}).")
    # The model's name has no part in the other checks, so any name stands in for none.
    asking = data.with_model(cfg, model or "none")
    problems = _ask_problems(asking)
    problem = data.setup_problem(data.setup_name(mode, rerank))
    if problem:
        problems.append(problem)
    _problems("Live questions are off:", problems)
    if cfg.vector_store is not None and not (cfg.output_dir / "record_manager.db").exists():
        st.info("This output folder has not indexed anything yet. If there is no index, run:")
        st.code(data.command("run", options=options), language="bash", wrap_lines=True)

    cap = asking.llm.daily_request_cap
    remaining = UsageLog(cfg.output_dir / USAGE_FILE, cap).remaining()
    st.text(f"Gemini requests remaining today: {remaining} of {cap}")
    if remaining == 0:
        st.warning("The daily request cap is reached. It resets at 00:00 UTC, or raise "
                   "llm.daily_request_cap.")

    st.text_input("Question", key="question")
    busy = "asking" in st.session_state
    st.button("Ask", key="ask", on_click=_queue,
              args=("asking", "question", "mode", "rerank", "model"),
              disabled=not model or bool(problems) or remaining == 0 or busy)
    job = st.session_state.pop("asking", None)
    if job is not None and not problems:
        question, mode, rerank, typed = job
        name = data.model_name(typed)  # checked again: it may have changed with the click
        if name:
            with st.spinner("Searching and asking Gemini..."):
                # Kept before anything that could stop this run, so a paid answer is not lost.
                st.session_state["answer"] = _answer(
                    question, data.with_model(data.with_retrieval(cfg, mode, rerank), name),
                    stamp)
        st.rerun()  # to draw the button and the remaining requests again

    shown = st.session_state.get("answer")
    if shown:
        st.subheader("Answer")
        st.text(f"Question: {shown['question']}")
        st.text(f"Setup: {shown['setup']}")
        st.text(f"Model: {shown['model']}")
        if "error" in shown:
            st.error("The question was not answered:")
            st.code(shown["error"], language=None, wrap_lines=True)
        else:
            _show_answer(shown)
    _examples(options, _model_option(cfg))


def _choose_example(number: int) -> None:
    st.session_state["example"] = number


def _examples(options: dict, no_model: str) -> None:
    st.subheader("Example questions")
    make = data.command("demo", "--save-examples", options=options) + no_model
    if not data.EXAMPLES_FILE.exists():
        st.info("No saved example answers yet. This asks Gemini once per example and saves "
                "the answers:")
        st.code(make, language="bash", wrap_lines=True)
        return
    try:
        saved = data.load_examples(data.EXAMPLES_FILE)
    except (OSError, ValueError):
        st.error("The saved example answers file is damaged. Write it again with:")
        st.code(make, language="bash", wrap_lines=True)
        return
    st.caption("Saved answers: showing one sends nothing to Gemini.")
    st.text(saved["showcase_note"])
    for number, example in enumerate(saved["examples"]):
        button, question = st.columns([1, 5])
        button.button(f"Example {number + 1}", key=f"example_{number}", on_click=_choose_example,
                      args=(number,))
        question.text(example["question"])
    number = st.session_state.get("example")
    if number is None or number >= len(saved["examples"]):
        return
    example = saved["examples"][number]
    setup = data.setup_name(example["setup"]["mode"], bool(example["setup"].get("rerank")))
    st.text(f"Saved answer, recorded {example['date']} with {example['model']}, setup {setup}")
    st.text(f"Question: {example['question']}")
    _show_answer(example)


# Compare


def _compare(question: str, cfg: Config, stamp: tuple) -> dict:
    """Every setup on its own, so that one that fails leaves the others."""
    results = {}
    for name in data.SETUPS:
        problem = data.setup_problem(name)
        if problem:
            results[name] = {"problem": problem}
            continue
        try:
            check_question(question)
            setup = data.with_retrieval(cfg, *data.SETUPS[name])
            store = _shared_searcher(data.with_retrieval(cfg, "dense", False), stamp).store
            found = data.compare(question, cfg, store, setups=[name],
                                 make_searcher=lambda c, _: _shared_searcher(c, stamp))[name]
            results[name] = {"score_kind": Searcher(setup, store).score_kind, "sources": found}
        except Exception as exc:
            results[name] = {"problem": _error_text(exc)}
    return results


def _compare_tab(cfg: Config, options: dict, stamp: tuple) -> None:
    st.caption("One question under all four search setups. Nothing is sent to Gemini.")
    problems = _index_problems(cfg)
    _problems("Comparing is off:", problems)
    st.text_input("Question", key="compare_question")
    st.button("Compare", key="compare", on_click=_queue, args=("comparing", "compare_question"),
              disabled=bool(problems))
    job = st.session_state.pop("comparing", None)
    if job is not None and not problems:
        with st.spinner("Searching..."):
            st.session_state["compared"] = (job[0], _compare(job[0], cfg, stamp))
    if "compared" not in st.session_state:
        return
    question, results = st.session_state["compared"]
    st.text(f"Question: {question}")
    st.caption("Higher scores are better within one setup. Scores are of different kinds and "
               "are not comparable between setups.")
    for column, (name, result) in zip(st.columns(len(results)), results.items()):
        with column:
            st.subheader(name)
            if "problem" in result:
                st.warning("Not available:")
                st.code(result["problem"], language=None, wrap_lines=True)
                continue
            st.text(f"Score: {result['score_kind']}")
            if not result["sources"]:
                st.text("No passages found.")
            for number, source in enumerate(result["sources"], 1):
                st.text(f"{number}. {source.title} (score {source.score:.3f})")
                _source(source.source)
                with st.expander(f"Passage {number}"):
                    st.text(source.text)


# Results


def _chart(rows: list[dict], metrics: tuple[str, ...]) -> None:
    """Comparable rows only, numbered as in the table."""
    values = {}
    for number, row in enumerate(rows, 1):
        if row["comparable"] != "yes":
            continue
        numbers = {m: row[m].split(" ")[0] for m in metrics}
        values[f"{number}. {row['search']}"] = {
            m: float(text) for m, text in numbers.items() if text != data.DASH}
    frame = pd.DataFrame.from_dict(values, orient="index")
    if not frame.empty:
        st.bar_chart(frame, stack=False)


def _results_tab(cfg: Config, options: dict, out_dirs: list[Path]) -> None:
    folders = data.report_folders(out_dirs)
    reports = data.newest_per_setup(r for f in folders for r in data.read_reports(f))
    st.caption("The newest report of each setup, from the eval folder of each output folder and "
               "of the folders beside it. Averages show how many questions they cover.")
    if folders:
        st.text("Read from: " + ", ".join(map(str, folders)))
    if not reports:
        st.info("No reports yet. The commands below create them.")
    commands = {
        "retrieval": data.command("eval", "retrieval", options=options),
        "answers": data.command("eval", "answers", options=options) + _model_option(cfg),
    }
    charts = {"retrieval": [("recall", "precision", "hit", "mrr")],
              "answers": [("faithful", "cited", "citation_hits_gold"), ("correctness",)]}
    titles = {"retrieval": "Retrieval", "answers": "Answers (correctness is 0 to 2)"}
    for kind, command in commands.items():
        st.subheader(titles[kind])
        rows = data.report_rows(reports, kind)
        if not rows:
            st.code(command, language="bash", wrap_lines=True)
            continue
        st.dataframe(pd.DataFrame(rows, index=range(1, len(rows) + 1)))
        for metrics in charts[kind]:
            _chart(rows, metrics)


def _safely(part, *args) -> None:
    """A failure in one tab is a message there, not a broken page."""
    try:
        part(*args)
    except Exception as exc:  # a rerun or stop request is not an Exception
        st.error("This part of the page failed:")
        st.code(_error_text(exc), language=None, wrap_lines=True)


def main() -> None:
    # as the other commands do, from the working directory
    load_dotenv(find_dotenv(usecwd=True), override=False)
    options = json.loads(sys.argv[1])
    st.set_page_config(page_title="ragpipe demo", layout="wide")
    st.title("ragpipe demo")

    update_configs = [Path(path) for path in options["update_configs"]]
    cfg, problem = None, None
    try:
        cfg = load_config(Path(options["config"]), options["set"], strategy=options["strategy"])
        if options["search"] or options["rerank"] is not None:
            rerank = (cfg.retrieval.rerank is not None
                      if options["rerank"] is None else options["rerank"])
            cfg = data.with_retrieval(cfg, options["search"] or cfg.retrieval.mode, rerank)
    except Exception as exc:
        problem = scrub(f"{type(exc).__name__}: {exc}")
    out_dirs = [cfg.output_dir] if cfg else []
    for path in update_configs:
        try:
            out_dirs.append(load_config(path).output_dir)
        except Exception:  # the Update tab says what is wrong with it
            pass
    stamp = data.update_stamp(out_dirs)

    ask_tab, compare_tab, results_tab, update_tab = st.tabs(
        ["Ask", "Compare", "Results", "Update"])
    for tab, part, extra in ((ask_tab, _ask_tab, stamp), (compare_tab, _compare_tab, stamp),
                             (results_tab, _results_tab, out_dirs)):
        with tab:
            if cfg is None:
                st.error("The config cannot be read:")
                st.code(problem, language=None, wrap_lines=True)
            else:
                _safely(part, cfg, options, extra)
    with update_tab:
        _safely(render_update_tab, update_configs)


if __name__ == "__main__":
    main()
