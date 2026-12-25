"""LegalBench-RAG questions, with each labelled passage found again in the cleaned documents.

A benchmark gives character offsets into the raw file. Ingestion cleans the text, which moves
them, so the passage is cleaned the same way and searched for. Nothing is guessed: a question
with a passage that cannot be found is skipped, with the reason.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from ragpipe.config import Config
from ragpipe.documents import clean_text
from ragpipe.io import content_hash, make_id, read_jsonl


@dataclass
class GoldSpan:
    source: str  # of the indexed document, which for a duplicate file is the kept copy
    start: int  # in the cleaned text
    end: int
    text: str


@dataclass
class EvalItem:
    id: str
    question: str
    spans: list[GoldSpan]
    benchmark: str


class _Lost(Exception):
    """Why a passage cannot be used."""


def read_documents(cfg: Config) -> list[Document]:
    path = cfg.output_dir / "documents.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `ragpipe ingest` first")
    return read_jsonl(path)


def _read_benchmark(path: Path) -> list[tuple[str, list[tuple[str, int, int, str | None]]]]:
    """(question, [(file_path, start, end, answer)]) for each test in the file."""
    if not path.is_file():
        raise FileNotFoundError(f"benchmark file {path} not found")
    try:
        tests = json.loads(path.read_text(encoding="utf-8"))["tests"]
        return [(str(test["query"]),
                 [(str(s["file_path"]), int(s["span"][0]), int(s["span"][1]), s.get("answer"))
                  for s in test["snippets"]])
                for test in tests]
    except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(f"{path} is not a LegalBench benchmark file "
                         f"({type(exc).__name__}: {exc})") from exc


class _Corpus:
    """The raw files, and where each one is in the indexed documents."""

    def __init__(self, root: Path, documents: list[Document]):
        self.root = root
        self.by_hash = {d.metadata["content_hash"]: d for d in documents}
        self.sources = {d.metadata["source"] for d in documents}
        self._files: dict[str, tuple[str, Document] | _Lost] = {}

    def _load(self, name: str) -> tuple[str, Document]:
        path = self.root / name
        try:
            with path.open(encoding="utf-8", newline="") as fh:  # the offsets count every \r
                raw = fh.read()
        except FileNotFoundError:
            raise _Lost(f"{name}: not found under corpus_root") from None
        except (OSError, UnicodeDecodeError) as exc:
            raise _Lost(f"{name}: cannot be read ({type(exc).__name__})") from None
        # Matched by content, so a file left out as a duplicate is scored against the kept copy.
        doc = self.by_hash.get(content_hash(clean_text(raw)))
        if doc is None:
            if str(path.resolve()) in self.sources:
                raise _Lost(f"{name}: changed since it was ingested; run `ragpipe ingest` again")
            raise _Lost(f"{name}: not in documents.jsonl")
        return raw, doc

    def file(self, name: str) -> tuple[str, Document]:
        if name not in self._files:
            try:
                self._files[name] = self._load(name)
            except _Lost as exc:
                self._files[name] = exc
        found = self._files[name]
        if isinstance(found, _Lost):
            raise found
        return found

    def span(self, name: str, start: int, end: int, answer: str | None) -> GoldSpan:
        raw, doc = self.file(name)
        if not 0 <= start < end <= len(raw):
            raise _Lost(f"{name}: span [{start}, {end}] is outside the file")
        if answer is not None and raw[start:end] != answer:
            raise _Lost(f"{name}: span [{start}, {end}] does not match the answer text")
        wanted, text = clean_text(raw[start:end]), doc.page_content
        if not wanted:
            raise _Lost(f"{name}: span [{start}, {end}] is blank")
        places, at = [], text.find(wanted)
        while at >= 0:
            places.append(at)
            at = text.find(wanted, at + 1)
        if not places:
            raise _Lost(f"{name}: passage at [{start}, {end}] not found in the cleaned text")
        # Of several copies, the one at the nearest relative position in the file.
        expected = start / len(raw) * len(text)
        at = min(places, key=lambda place: abs(place - expected))
        return GoldSpan(doc.metadata["source"], at, at + len(wanted), wanted)


def load_items(cfg: Config) -> tuple[list[EvalItem], list[str]]:
    """The questions of ``evaluation.benchmarks``, and the skipped ones with their reasons."""
    settings = cfg.evaluation
    if settings is None:
        raise ValueError("evaluation needs an evaluation block in the config")
    names = [path.stem for path in settings.benchmarks]
    if len(set(names)) < len(names):
        raise ValueError("two evaluation.benchmarks files have the same name, which is what "
                         "tells their questions apart")
    benchmarks = [(path.stem, _read_benchmark(path)) for path in settings.benchmarks]
    if not settings.corpus_root.is_dir():
        raise FileNotFoundError(f"evaluation.corpus_root {settings.corpus_root} is not a folder")
    corpus = _Corpus(settings.corpus_root, read_documents(cfg))

    items: list[EvalItem] = []
    skipped: list[str] = []
    for benchmark, tests in benchmarks:
        seen: Counter[str] = Counter()
        for question, snippets in tests:
            seen[question] += 1
            # The same question can be asked twice, of other passages. Counted before any
            # skip, so that an id does not depend on what else could be found.
            repeat = [str(seen[question])] if seen[question] > 1 else []
            try:
                if not snippets:
                    raise _Lost("no labelled passages")
                spans = [corpus.span(*snippet) for snippet in snippets]
            except _Lost as exc:
                skipped.append(f"{benchmark}: {question!r}: {exc}")
                continue
            items.append(EvalItem(make_id(benchmark, question, *repeat), question, spans,
                                  benchmark))
    return items, skipped
