"""`ragpipe eval review`: what is shown, what is saved, agreement and the Langfuse scores.

Made-up reports and a fake Langfuse client; no network, no key and no model. Two tests use the
real Langfuse SDK with its HTTP transport replaced, and skip without it.
"""

import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from ragpipe import cli, observability
from ragpipe.cli import app
from ragpipe.evaluation.retrieval import write_report
from ragpipe.evaluation.review import HumanReview, agreement, load_report, sample
from ragpipe.observability import Tracer

runner = CliRunner()
GOOGLE_KEY = "AIza-fake-google-key-0013"
SECRET_KEY = "sk-lf-fake-secret-0013"
REASON = "JUDGEREASON"  # must never reach the screen


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """No real .env and no real key; the tests answer as a person at a terminal would."""
    monkeypatch.chdir(tmp_path)
    for name in ("GOOGLE_API_KEY", "PINECONE_API_KEY", "LANGFUSE_SECRET_KEY",
                 "LANGFUSE_PUBLIC_KEY", "LANGFUSE_BASE_URL", "LANGFUSE_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "_is_terminal", lambda: True)
    observability.reset_warnings()
    yield
    observability.reset_warnings()


def record(n, benchmark="privacy_qa", **changes):
    return {
        "id": f"item-{n}", "benchmark": benchmark, "question": f"QUESTION {n}?",
        "answer": f"ANSWER {n} [2].", "refused": False,
        "passages": [
            {"n": 1, "title": f"first{n}", "source": f"/c/first{n}.txt", "start_index": 0,
             "text": f"UNCITED {n}", "score": 0.9, "cited": False},
            {"n": 2, "title": f"second{n}", "source": f"/c/second{n}.txt", "start_index": 0,
             "text": f"CITED {n}", "score": 0.8, "cited": True}],
        "labelled": [{"source": f"/c/first{n}.txt", "start": 0, "end": 4,
                      "text": f"LABELLED {n}"}],
        "scores": {"faithful": 1.0, "correctness": 2},
        "verdict": {"faithful": True, "correctness": 2, "reason": f"{REASON} {n}"},
        "error": None, "trace_id": f"{n:032x}", **changes}


def write(tmp_path, records=None, name="answers-1.json", **changes):
    report = {"kind": "answers", "run_name": "r", "seed": 7,
              "observability": {"provider": "langfuse", "environment": "test",
                                "capture_content": True},
              "questions": [record(n) for n in range(3)] if records is None else records,
              **changes}
    path = tmp_path / name
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def reviews_file(path):
    return path.with_suffix(".reviews.jsonl")


def saved(path):
    file = reviews_file(path)
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text().splitlines()]


def review(path, *answers, args=()):
    """Run the command, typing each of ``answers`` on its own line."""
    return runner.invoke(app, ["eval", "review", str(path), *args],
                         input="".join(f"{a}\n" for a in answers))


YES = ("y", "2", "")


class Scores:
    """``client.api.scores``: keeps what is sent, by score id as Langfuse does."""

    def __init__(self):
        self.requests, self.held, self.fail, self.rejected = [], {}, None, 0

    def create(self, *, request, request_options=None):
        if self.fail:
            raise self.fail
        self.requests.append(request)
        self.held.update({score["id"]: score for score in request})
        return SimpleNamespace(rejected=self.rejected) if self.rejected else SimpleNamespace()


@pytest.fixture
def langfuse(monkeypatch):
    """A Langfuse that is reachable, standing in for ``tracing``."""
    fake = SimpleNamespace(scores=Scores(), configs=[], on=True)

    @contextmanager
    def traced(cfg, name, tags):
        fake.configs.append(cfg.observability)
        client = SimpleNamespace(api=SimpleNamespace(scores=fake.scores))
        yield Tracer(client=client if fake.on else None)

    monkeypatch.setattr(cli, "tracing", traced)
    return fake


# --- the tests the plan names ------------------------------------------------


def test_judge_verdict_hidden_until_answered(tmp_path, monkeypatch):
    path = write(tmp_path, [record(0)])
    seen = []
    real = cli.typer.prompt

    def prompt(text, *args, **kwargs):
        seen.append(sys.stdout.buffer.getvalue().decode())
        return real(text, *args, **kwargs)

    monkeypatch.setattr(cli.typer, "prompt", prompt)
    result = review(path, "maybe", "y", "7", "2", "my note")

    assert result.exit_code == 0
    for shown in ("QUESTION 0?", "ANSWER 0 [2].", "CITED 0", "UNCITED 0", "LABELLED 0"):
        assert shown in seen[0]
    assert REASON not in result.output
    for before in seen:  # no score, and nothing of the judge's agreement, while asking
        assert "%" not in before and "0.9" not in before and "judge" not in before.lower()


def test_saved_after_each_item(tmp_path, monkeypatch):
    path = write(tmp_path)
    on_disk = []
    real = cli.typer.prompt

    def prompt(text, *args, **kwargs):
        on_disk.append(len(saved(path)))
        return real(text, *args, **kwargs)

    monkeypatch.setattr(cli.typer, "prompt", prompt)
    first = review(path, *YES, "y")  # the input ends in the middle of the second item

    assert first.exit_code == 1 and "1 review saved" in first.output
    assert on_disk == [0, 0, 0, 1, 1]  # written before the next item was asked about
    done = saved(path)[0]["item_id"]

    second = review(path, *YES, *YES)
    assert second.exit_code == 0
    ids = [row["item_id"] for row in saved(path)]
    assert len(ids) == 3 == len(set(ids)) and ids[0] == done
    assert f"QUESTION {done[-1]}?" not in second.output


def test_scores_sent_to_langfuse(tmp_path, langfuse):
    path = write(tmp_path, [record(0)])
    assert review(path, "n", "1", "why").exit_code == 0
    assert review(path).exit_code == 0  # nothing left to ask; the scores are sent again

    first, second = langfuse.scores.requests
    assert first == second and len(langfuse.scores.held) == 2
    by_name = {score["name"]: score for score in first}
    assert set(by_name) == {"human_faithful", "human_correctness"}
    assert by_name["human_faithful"]["value"] == 0.0
    assert by_name["human_correctness"]["value"] == 1.0
    for score in first:
        assert score["traceId"] == f"{0:032x}" and score["comment"] == "why"
        assert score["environment"] == "test" and score["timestamp"]
    assert langfuse.configs[0].environment == "test"


def test_review_works_without_langfuse(tmp_path):
    path = write(tmp_path)  # observability is configured, but no key is set
    result = review(path, *YES, *YES, *YES)
    assert result.exit_code == 0 and len(saved(path)) == 3
    assert "not sent" in result.output and "n = 3" in result.output


def test_agreement(tmp_path):
    records = [record(n) for n in range(10)]
    reviews = [HumanReview(item_id=f"item-{n}", faithful=n < 8, correctness=2 if n < 7 else 0,
                           note="") for n in range(10)]
    assert agreement({"questions": records}, reviews) == {
        "faithful": 0.8, "correctness": 0.7, "n": 10}
    # the same item twice counts once, and an unknown one not at all
    twice = [*reviews, reviews[0], HumanReview(item_id="x", faithful=True, correctness=2, note="")]
    assert agreement({"questions": records}, twice)["n"] == 10
    assert agreement({"questions": records}, []) == {"faithful": 0.0, "correctness": 0.0, "n": 0}

    path = write(tmp_path, records)
    answers = []
    for _ in range(10):
        answers += ["y", "2", ""]
    result = review(path, *answers)
    assert "faithful 100% (n = 10)" in result.output
    assert "correctness 100% (n = 10)" in result.output
    assert "rough signal" in result.output and "below 80%" not in result.output


def test_refusals_and_failed_items_excluded(tmp_path):
    records = [record(0),
               record(1, refused=True, verdict=None, scores={"correctness": 0}),
               record(2, error="judge: blocked", verdict=None, scores={}),
               record(3, answer=None, passages=[], error="answer: down", verdict=None)]
    path = write(tmp_path, records)
    result = review(path, *YES)
    assert result.exit_code == 0 and [row["item_id"] for row in saved(path)] == ["item-0"]
    assert "QUESTION 1?" not in result.output and "QUESTION 2?" not in result.output
    reviews = [HumanReview(item_id=f"item-{n}", faithful=True, correctness=2, note="")
               for n in range(4)]
    assert agreement({"questions": records}, reviews)["n"] == 1


# --- input, terminal and display ---------------------------------------------


def test_invalid_input_is_asked_again(tmp_path):
    path = write(tmp_path, [record(0)])
    result = review(path, "", "perhaps", "No", "", "3", "1.0", "1", "")
    assert result.exit_code == 0
    assert saved(path)[0]["faithful"] is False and saved(path)[0]["correctness"] == 1


def test_needs_a_terminal(tmp_path, monkeypatch):
    path = write(tmp_path)
    monkeypatch.setattr(cli, "_is_terminal", lambda: False)
    result = review(path, *YES)
    assert result.exit_code == 2 and "terminal" in result.output
    assert not reviews_file(path).exists()


def test_cited_passages_first_and_text_cleaned(tmp_path):
    nasty = record(0, question="QUE\x1b[31mSTION\u202e?", answer="line one\x07\nline two\x1b]0;x\x07")
    nasty["passages"][1]["text"] = "CITED \x9b2J\r\n" + "long " * 3000 + "END"
    nasty["labelled"][0]["text"] = "LAB\x00ELLED"
    result = review(write(tmp_path, [nasty]), *YES)
    assert result.exit_code == 0
    for character in "\x1b\x07\x9b\x00\u202e\r":
        assert character not in result.output
    assert "line one\n" in result.output and "END" in result.output and "LABELLED" in result.output
    assert result.output.index("[2] (cited)") < result.output.index("[1] first0")


def test_n_is_the_size_of_a_fixed_sample(tmp_path):
    records = [record(n, "privacy_qa" if n < 6 else "contractnli") for n in range(12)]
    path = write(tmp_path, records)
    assert review(path, *YES, *YES, args=("-n", "2")).exit_code == 0
    first = [row["item_id"] for row in saved(path)]
    assert {int(i.split("-")[1]) < 6 for i in first} == {True, False}  # both benchmarks

    again = review(path, args=("-n", "2"))
    assert again.exit_code == 0 and len(saved(path)) == 2 and "QUESTION" not in again.output

    assert review(path, *YES, *YES, args=("-n", "4")).exit_code == 0
    assert [row["item_id"] for row in saved(path)][:2] == first and len(saved(path)) == 4

    other = write(tmp_path, list(reversed(records)), name="answers-2.json")
    review(other, *YES, *YES, args=("-n", "2"))
    assert [row["item_id"] for row in saved(other)] == first  # the order in the file is nothing


# --- the reviews file --------------------------------------------------------


@pytest.mark.parametrize("tail", [b'{"report": "ab', b"\x00\x00", b'{"note": "\xc3'])
def test_half_written_line_is_repaired(tmp_path, tail):
    path = write(tmp_path)
    review(path, *YES)
    with reviews_file(path).open("ab") as handle:
        handle.write(tail)
    result = review(path, *YES, *YES)
    assert result.exit_code == 0 and len(saved(path)) == 3


def test_whole_last_line_without_newline_is_kept(tmp_path):
    path = write(tmp_path)
    review(path, *YES)
    reviews_file(path).write_bytes(reviews_file(path).read_bytes().rstrip(b"\n"))
    assert review(path, *YES, *YES).exit_code == 0 and len(saved(path)) == 3


@pytest.mark.parametrize("change", ["other report", "unknown item", "damaged line"])
def test_reviews_that_do_not_belong_are_refused(tmp_path, change):
    path = write(tmp_path)
    review(path, *YES)
    file = reviews_file(path)
    if change == "other report":
        write(tmp_path, run_name="another")
    elif change == "unknown item":
        row = {**saved(path)[0], "item_id": "nowhere"}
        file.write_text(file.read_text() + json.dumps(row) + "\n")
    else:
        file.write_text("not json\n" + file.read_text())
    before = file.read_bytes()
    result = review(path, *YES, *YES)
    assert result.exit_code == 2 and file.name in result.output
    assert file.read_bytes() == before


def test_second_session_is_refused(tmp_path):
    import fcntl

    path = write(tmp_path)
    with reviews_file(path).open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        result = review(path, *YES)
    assert result.exit_code == 3 and saved(path) == []


@pytest.mark.parametrize("content", [
    None,  # no such file
    b"", b"{", b"\xff\xfe", b"[1]", b"[" * 100_000,
    json.dumps({"items": 3, "averages": {}, "questions": []}).encode(),  # a retrieval report
    json.dumps({"kind": "answers", "seed": 1}).encode(),
    json.dumps({"kind": "answers", "seed": 1, "questions": [
        {"id": "a", "verdict": {"reason": REASON}}]}).encode(),
    json.dumps({"kind": "answers", "seed": 1, "questions": [
        record(0, verdict={"faithful": REASON, "correctness": 2, "reason": REASON})]}).encode(),
    json.dumps({"kind": "answers", "seed": 1, "questions": [record(0), record(0)]}).encode(),
])
def test_not_an_answers_report(tmp_path, content):
    path = tmp_path / "answers-bad.json"
    if content is not None:
        path.write_bytes(content)
    result = review(path, *YES)
    assert result.exit_code == 2 and "Error:" in result.output
    assert REASON not in result.output and not reviews_file(path).exists()


# --- Langfuse ----------------------------------------------------------------


def test_items_without_a_trace_are_only_saved(tmp_path, langfuse):
    path = write(tmp_path, [record(0, trace_id=None)])
    result = review(path, *YES)
    assert result.exit_code == 0 and len(saved(path)) == 1
    assert langfuse.configs == [] and langfuse.scores.requests == []


@pytest.mark.parametrize("settings, sent", [
    ({"capture_content": True}, "see [masked]"),
    ({"capture_content": False}, None),
    ("absent", None),  # an older report does not say, so the note stays here
])
def test_note_is_masked_and_needs_capture_content(tmp_path, monkeypatch, langfuse, settings, sent):
    monkeypatch.setenv("GOOGLE_API_KEY", GOOGLE_KEY)
    path = write(tmp_path, [record(0)], observability=settings)
    if settings == "absent":
        data = json.loads(path.read_text())
        del data["observability"]
        path.write_text(json.dumps(data))
    assert review(path, "y", "2", f"see {GOOGLE_KEY}").exit_code == 0
    assert GOOGLE_KEY not in reviews_file(path).read_text()
    assert [score.get("comment") for score in langfuse.scores.requests[0]] == [sent, sent]


@pytest.mark.parametrize("failure", ["raises", "rejects"])
def test_failed_send_warns_once_and_the_next_run_sends(tmp_path, langfuse, caplog, failure):
    path = write(tmp_path)
    if failure == "raises":
        langfuse.scores.fail = ConnectionError(f"down {REASON}")
    else:
        langfuse.scores.rejected = 2
    with caplog.at_level(logging.WARNING):
        result = review(path, *YES, *YES, *YES)
    assert result.exit_code == 0 and len(saved(path)) == 3 and "not sent" in result.output
    assert len(caplog.records) == 1 and REASON not in caplog.text

    langfuse.scores.fail, langfuse.scores.rejected = None, 0
    result = review(path)
    assert len(langfuse.scores.requests[-1]) == 6 and "sent 6 scores" in result.output


def test_quitting_still_sends_what_was_reviewed(tmp_path, langfuse):
    path = write(tmp_path)
    assert review(path, *YES).exit_code == 1
    assert len(langfuse.scores.held) == 2


def test_report_records_the_observability_settings(tmp_path):
    from test_eval_answers import Bench, run

    bench = Bench(tmp_path, n=1, observability={"capture_content": False})
    assert run(bench)["observability"] == {
        "provider": "langfuse", "environment": "development", "capture_content": False}
    assert run(Bench(tmp_path, n=1))["observability"] is None


def test_a_report_of_eval_answers_is_read(tmp_path):
    from test_eval_answers import Bench, run

    path = write_report(run(Bench(tmp_path, n=1)), tmp_path, "answers")
    loaded = load_report(path)
    assert len(sample(loaded, 10)) == 2


@pytest.mark.parametrize("status", [202, 401])
def test_real_sdk_request(tmp_path, monkeypatch, status):
    """The method and the field names are those of the installed SDK, whose client raises
    when Langfuse does not take the scores."""
    langfuse_sdk = pytest.importorskip("langfuse")
    httpx = pytest.importorskip("httpx")
    from ragpipe.evaluation.review import send_scores

    posted = []

    def handle(request):
        posted.append((request.method, request.url.path, json.loads(request.content)))
        body = ({"ids": [s["id"] for s in posted[-1][2]], "accepted": 2}
                if status == 202 else {"message": "no"})
        return httpx.Response(status, json=body)

    client = langfuse_sdk.Langfuse(
        public_key=f"pk-test-review-{status}", secret_key=SECRET_KEY, base_url="http://langfuse.invalid",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handle)), tracing_enabled=False)
    row = {"item_id": "item-0", "faithful": True, "correctness": 2, "note": "n",
           "reviewed_at": "2026-12-25T10:00:00+00:00"}
    report = {"questions": [record(0)]}
    if status == 202:
        assert send_scores(client, report, [row], capture=True, environment="test") == 2
        method, url, body = posted[0]
        assert (method, url) == ("POST", "/api/public/scores")
        assert body[0]["traceId"] == f"{0:032x}" and body[0]["dataType"] == "NUMERIC"
        assert body[0]["timestamp"] == "2026-12-25T10:00:00+00:00"
    else:
        with pytest.raises(Exception):
            send_scores(client, report, [row], capture=True, environment="test")
