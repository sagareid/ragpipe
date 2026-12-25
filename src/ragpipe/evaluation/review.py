"""Your own scores for answers the judge graded, and how often the two agree.

This module reads the report, keeps the reviews file and sends the scores. The questions are
shown and asked by ``ragpipe eval review`` in the command line, which shows nothing of the
judge's verdict.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from ragpipe.config import ObservabilityConfig
from ragpipe.io import make_id
from ragpipe.lock import BusyError
from ragpipe.observability import scrub

SEND_BATCH = 100
REQUEST_OPTIONS = {"timeout_in_seconds": 10, "max_retries": 2}


class HumanReview(BaseModel):
    """One answer as you graded it."""

    model_config = ConfigDict(strict=True)

    item_id: str
    faithful: bool
    correctness: Literal[0, 1, 2]
    note: str


class _Row(HumanReview):
    """A line of the reviews file: the review, the report it is of, and when it was made."""

    model_config = ConfigDict(strict=True, extra="forbid")

    report: str
    reviewed_at: str


# The report: only what the review uses. Text is never converted.


class _Part(BaseModel):
    model_config = ConfigDict(strict=True)


class _Passage(_Part):
    n: int
    title: str
    source: str
    text: str
    cited: bool


class _Labelled(_Part):
    source: str
    text: str


class _Verdict(_Part):
    faithful: bool
    correctness: Literal[0, 1, 2]


class _Question(_Part):
    id: str
    benchmark: str
    question: str
    answer: str | None
    passages: list[_Passage]
    labelled: list[_Labelled]
    verdict: _Verdict | None
    error: str | None
    trace_id: str | None


class _Report(_Part):
    kind: Literal["answers"]
    seed: int
    questions: list[_Question]
    observability: ObservabilityConfig | None = None


def load_report(path: Path) -> dict:
    """The answers report at ``path``, with ``fingerprint`` added, else ``ValueError``.

    The message never quotes the file, which holds the judge's verdicts.
    """
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        raise ValueError(f"there is no report at {path}") from None
    except OSError as exc:
        raise ValueError(f"cannot read {path} ({type(exc).__name__})") from None
    try:
        report = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError(f"{path} is damaged: it is not JSON") from None
    if not isinstance(report, dict) or report.get("kind") != "answers":
        raise ValueError(f"{path} is not a report of `ragpipe eval answers`; give an "
                         "answers-*.json file")
    try:
        _Report.model_validate(report)
    except ValidationError as exc:
        where = ".".join(str(part) for part in exc.errors(include_input=False)[0]["loc"])
        raise ValueError(f"{path} is damaged: unexpected content at {where}") from None
    ids = [question["id"] for question in report["questions"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} is damaged: it holds an item id twice")
    report["fingerprint"] = hashlib.sha256(raw).hexdigest()
    return report


def observability_settings(report: dict) -> ObservabilityConfig | None:
    """Those of the run that made the report, or None when it was not traced.

    A report from before these were recorded does not say whether content may be sent, so
    then it may not.
    """
    if "observability" not in report:
        return ObservabilityConfig(capture_content=False)
    settings = report["observability"]
    return None if settings is None else ObservabilityConfig.model_validate(settings)


def reviewable(report: dict) -> list[dict]:
    """The questions the judge gave a verdict on: refused and failed ones have none."""
    return [q for q in report["questions"] if q.get("verdict") and not q.get("error")]


def sample(report: dict, n: int) -> list[dict]:
    """The first ``n`` reviewable questions, from each benchmark in turn, in an order fixed
    by the report's ``evaluation.seed``. A larger ``n`` adds to a smaller one."""
    seed = str(report["seed"])
    groups: dict[str, list[dict]] = {}
    for question in reviewable(report):
        groups.setdefault(question["benchmark"], []).append(question)
    ordered = [sorted(groups[name], key=lambda q: (make_id(seed, q["id"]), q["id"]))
               for name in sorted(groups)]
    ranked = sorted((position, group, q) for group, queue in enumerate(ordered)
                    for position, q in enumerate(queue))
    return [q for _, _, q in ranked[:n]]


def agreement(report: dict, reviews: list[HumanReview]) -> dict[str, float]:
    """The share of reviewed answers on which the judge gave the same ``faithful`` and the
    same ``correctness``, and ``n``, how many were compared. Both shares are 0 when ``n`` is.
    """
    verdicts = {q["id"]: q["verdict"] for q in reviewable(report)}
    compared = {r.item_id: r for r in reviews if r.item_id in verdicts}  # each item once
    n = len(compared)
    out = {name: sum(getattr(r, name) == verdicts[key][name] for key, r in compared.items())
           / n if n else 0.0 for name in ("faithful", "correctness")}
    return {**out, "n": n}


def reviews_path(report_path: Path) -> Path:
    """``answers-x.json`` has its reviews in ``answers-x.reviews.jsonl``, beside it."""
    return Path(report_path).with_suffix(".reviews.jsonl")


class ReviewFile:
    """The reviews of one report, one JSON line each, on disk as soon as they are added.

    Opening it locks it, so that two sessions cannot review at once. A last line that was
    only half written is removed. Anything else that does not belong is refused and the file
    is left as it is.
    """

    def __init__(self, report_path: Path, report: dict):
        self.path = reviews_path(report_path)
        self._fingerprint = report["fingerprint"]
        self._ids = {q["id"] for q in reviewable(report)}
        self.rows: dict[str, dict] = {}

    @property
    def reviews(self) -> list[HumanReview]:
        return [HumanReview(**{name: row[name] for name in HumanReview.model_fields})
                for row in self.rows.values()]

    def __enter__(self) -> "ReviewFile":
        try:
            self._file = open(self.path, "a+b")
        except OSError as exc:
            raise ValueError(f"cannot open {self.path} ({type(exc).__name__})") from None
        try:
            try:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise BusyError(f"{self.path} is in use by another review") from None
            self._load()
        except BaseException:
            self._file.close()
            raise
        return self

    def __exit__(self, *_: object) -> None:
        self._file.close()  # which also releases the lock

    def _load(self) -> None:
        self._file.seek(0)
        content = self._file.read()
        *lines, tail = content.split(b"\n")
        for number, line in enumerate(lines, 1):
            row = self._parse(line)
            if row is None:
                raise ValueError(f"{self.path}: line {number} is damaged; correct or remove it")
            self._keep(row, number)
        if not tail:
            return
        row = self._parse(tail)
        if row is None:  # a write that was cut off
            self._file.truncate(len(content) - len(tail))
        else:  # whole, but for its line break
            self._keep(row, len(lines) + 1)
            self._write(b"\n")

    @staticmethod
    def _parse(line: bytes) -> dict | None:
        try:
            return _Row.model_validate_json(line).model_dump()
        except ValueError:
            return None

    def _keep(self, row: dict, number: int) -> None:
        if row["report"] != self._fingerprint:
            raise ValueError(f"{self.path} holds reviews of a report with other content; move "
                             "it elsewhere to review this one")
        if row["item_id"] not in self._ids:
            raise ValueError(f"{self.path}: line {number} is about an item that the report "
                             "has no verdict for")
        self.rows[row["item_id"]] = row  # an item counts once

    def add(self, review: HumanReview) -> None:
        """Write one review to disk. A second one of the same item is not taken."""
        if review.item_id in self.rows:
            return
        row = _Row(**{**review.model_dump(), "note": scrub(review.note)},
                   report=self._fingerprint,
                   reviewed_at=datetime.now(timezone.utc).isoformat()).model_dump()
        self._write(json.dumps(row).encode("ascii") + b"\n")
        self.rows[row["item_id"]] = row

    def _write(self, data: bytes) -> None:
        try:
            self._file.write(data)
            self._file.flush()
            os.fsync(self._file.fileno())
        except OSError as exc:
            raise ValueError(f"cannot save the review in {self.path} "
                             f"({type(exc).__name__}: {exc.strerror})") from None


def scores_of(report: dict, rows: list[dict], *, capture: bool,
              environment: str) -> list[dict]:
    """``human_faithful`` and ``human_correctness`` for each review of a traced item, with the
    field names of Langfuse's API.

    The id and the time of a score are fixed, so that sending it again replaces it. The note
    goes as the comment only when ``capture`` allows.
    """
    traces = {q["id"]: q["trace_id"] for q in report["questions"]}
    out = []
    for row in rows:
        trace = traces.get(row["item_id"])
        if not trace:
            continue
        for name in ("faithful", "correctness"):
            score = {"id": make_id(trace, row["item_id"], f"human_{name}"), "traceId": trace,
                     "name": f"human_{name}", "value": float(row[name]), "dataType": "NUMERIC",
                     "timestamp": row["reviewed_at"], "environment": environment}
            if capture and row["note"]:
                score["comment"] = scrub(row["note"])
            out.append(score)
    return out


def send_scores(client: Any, report: dict, rows: list[dict], *, capture: bool,
                environment: str) -> int:
    """Send the scores and return how many, raising unless Langfuse took them all.

    ``client.create_score`` only queues a score and keeps quiet when it is lost, so this
    uses the request underneath it, ``client.api.scores.create``.
    """
    scores = scores_of(report, rows, capture=capture, environment=environment)
    for start in range(0, len(scores), SEND_BATCH):
        reply = client.api.scores.create(request=scores[start:start + SEND_BATCH],
                                         request_options=REQUEST_OPTIONS)
        if getattr(reply, "rejected", 0):
            raise RuntimeError(f"{reply.rejected} scores rejected")
    return len(scores)
