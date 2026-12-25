import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from ragpipe import runs
from ragpipe.lock import output_lock
from ragpipe.runs import RunStatus, read_status, start_update, write_status


def status(**changes):
    base = RunStatus(run_id="abc", pid=os.getpid(), started_at="2026-12-25T10:00:00+00:00",
                     finished_at=None, exit_code=None, counts={"chunks": 3},
                     errors=[{"stage": "crawl", "message": "one page failed: é \udcff"}],
                     process_start=runs._process_start(os.getpid()))
    return replace(base, **changes)


def dead_pid():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


def wait_for(condition, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = condition()
        if found:
            return found
        time.sleep(0.02)
    pytest.fail("timed out")


def gone(pid):
    """Reaped: not even a zombie is left. Never reaps it itself."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_status_round_trip(tmp_path):
    out = tmp_path / "new" / "data"
    write_status(out, status())
    assert read_status(out) == status()
    finished = status(finished_at="2026-12-25T10:05:00+00:00", exit_code=0)
    write_status(out, finished)
    assert read_status(out) == finished and finished.state == "ok"
    assert replace(finished, exit_code=1).state == "failed"
    assert [p.name for p in out.iterdir()] == ["run_status.json"]  # no temp file left


def test_failed_write_keeps_the_old_status(tmp_path, monkeypatch):
    write_status(tmp_path, status())

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(runs.os, "replace", fail)
    with pytest.raises(OSError):
        write_status(tmp_path, status(run_id="next"))
    assert read_status(tmp_path).run_id == "abc"
    assert [p.name for p in tmp_path.iterdir()] == ["run_status.json"]


GOOD = asdict(status(errors=[]))


@pytest.mark.parametrize("content", [
    b"", b"{", b"\xff\xfe", b"[]", b"null", b'"text"', b"{}", b"[" * 100_000,
    *(json.dumps({**GOOD, key: value}).encode() for key, value in [
        ("run_id", 1), ("pid", "1"), ("pid", True), ("pid", 1.5), ("started_at", None),
        ("finished_at", 3), ("exit_code", "0"), ("counts", []), ("counts", {"a": "1"}),
        ("errors", {}), ("errors", ["text"]), ("errors", [{"stage": 1}]),
        ("process_start", 5)]),
    json.dumps({**GOOD, "finished_at": "x", "exit_code": None}).encode(),
    json.dumps({k: v for k, v in GOOD.items() if k != "counts"}).encode(),
])
def test_corrupt_status_is_none(tmp_path, content):
    (tmp_path / "run_status.json").write_bytes(content)
    assert read_status(tmp_path) is None


def test_missing_or_unreadable_status_is_none(tmp_path):
    assert read_status(tmp_path) is None
    assert read_status(tmp_path / "nowhere") is None
    (tmp_path / "run_status.json").mkdir()
    assert read_status(tmp_path) is None


def test_running_process_is_running():
    assert status().state == "running"


def test_dead_process_is_interrupted(tmp_path):
    write_status(tmp_path, status(pid=dead_pid()))
    assert read_status(tmp_path).state == "interrupted"


@pytest.mark.parametrize("pid", [0, -1, 2 ** 80])
def test_impossible_pid_is_interrupted(pid):
    assert status(pid=pid).state == "interrupted"


def test_reused_pid_is_interrupted():
    """The pid is alive, but belongs to a process that started at another time or boot."""
    if status().process_start is None:
        pytest.skip("needs /proc")
    assert status(process_start="another-boot:1").state == "interrupted"


def test_zombie_child_is_not_running():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # exited, not reaped
        assert status(pid=child.pid, process_start=None).state == "interrupted"
    finally:
        child.wait()


def test_another_users_process_does_not_crash(monkeypatch):
    def refused(pid, signal):
        raise PermissionError

    monkeypatch.setattr(runs.os, "kill", refused)
    assert status().state == "running"


@pytest.mark.parametrize("waitid", [True, False])
def test_without_proc(monkeypatch, tmp_path, waitid):
    monkeypatch.setattr(runs, "_PROC", tmp_path / "no-proc")
    if not waitid:
        monkeypatch.delattr(runs.os, "waitid")
    assert runs._process_start(os.getpid()) is None
    assert status(process_start="boot:1").state == "running"  # cannot tell, so the pid decides
    assert status(pid=dead_pid()).state == "interrupted"
    if waitid:
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
            assert status(pid=child.pid).state == "interrupted"
            assert child.wait() == 0  # the check did not reap it
        finally:
            child.wait()


# start_update


class FakePopen:
    calls = []

    def __init__(self, command, **options):
        self.pid = 4242
        FakePopen.calls.append((command, options))

    def wait(self):
        return 0


@pytest.fixture
def popen(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    FakePopen.calls = []
    monkeypatch.setattr(runs.subprocess, "Popen", FakePopen)
    return FakePopen.calls


@pytest.mark.parametrize("approve_count,arguments", [
    (None, ["run", "-c", "-my config.yaml"]),
    (39, ["index", "-c", "-my config.yaml", "--approve-count", "39"]),
])
def test_start_update_command(popen, tmp_path, approve_count, arguments):
    process, log = start_update(Path("-my config.yaml"), approve_count=approve_count)
    [(command, options)] = popen
    assert command == [sys.executable, "-m", "ragpipe.cli", *arguments]
    assert options["stdin"] == subprocess.DEVNULL and options["start_new_session"] is True
    assert not options.get("shell") and "cwd" not in options  # the caller's folder
    assert options["stdout"].name == str(log) and options["stderr"] == subprocess.STDOUT
    assert process.pid == 4242
    assert log.parent == tmp_path / "data" / "logs"
    assert log.name.startswith("run-") and log.suffix == ".log" and log.exists()


def test_logs_within_one_second_differ(popen, monkeypatch):
    monkeypatch.setattr(runs, "_log_stamp", lambda: "20261225T100000Z")
    logs = [start_update(Path("c.yaml"))[1] for _ in range(3)]
    assert len(set(logs)) == 3 and all(log.exists() for log in logs)


@pytest.mark.parametrize("count", [0, -1])
def test_start_update_refuses_count_below_one(popen, tmp_path, count):
    with pytest.raises(ValueError, match="approve_count"):
        start_update(Path("c.yaml"), approve_count=count)
    assert popen == [] and not (tmp_path / "data").exists()


# Real processes


@pytest.fixture
def project(monkeypatch, tmp_path):
    """A folder with a config whose paths are relative, and no keys or .env."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("Some text.", encoding="utf-8")
    config = Path("-my config.yaml")
    config.write_text("ingestion: {paths: [docs]}\noutput_dir: out\n", encoding="utf-8")
    return config


@pytest.fixture
def started():
    """Kills whatever a test leaves running."""
    processes = []
    yield processes
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_finished_child_is_not_running(project, started):
    process, log = start_update(project)
    started.append(process)
    wait_for(lambda: gone(process.pid))  # reaped by start_update, nothing here waited for it
    assert status(pid=process.pid, process_start=None).state == "interrupted"
    found = read_status(Path("out"))
    assert found.state == "ok" and found.pid == process.pid, log.read_text()
    assert "run_id:" in log.read_text()


def test_new_run_is_told_apart_from_the_previous_one(project, started):
    """Between Popen and the first status the file still holds the previous run."""
    previous = status(run_id="previous", finished_at="2026-12-25T09:00:00+00:00", exit_code=0)
    write_status(Path("out"), previous)

    def is_new(process):
        found = read_status(Path("out"))
        return found.pid == process.pid and found.run_id != previous.run_id

    with output_lock(Path("out")):  # the child cannot write: it is refused as busy
        process, log = start_update(project)
        started.append(process)
        assert not is_new(process)
        assert process.wait(timeout=30) == 3, log.read_text()
    assert read_status(Path("out")) == previous and "busy" in log.read_text()

    process, log = start_update(project)
    started.append(process)
    wait_for(lambda: is_new(process))
    assert process.wait(timeout=30) == 0, log.read_text()


def test_update_survives_its_parent(project, started):
    code = ("import sys\nfrom pathlib import Path\nfrom ragpipe.runs import start_update\n"
            "print(start_update(Path(sys.argv[1]))[0].pid)\n")
    parent = subprocess.run([sys.executable, "-c", code, str(project)], capture_output=True,
                            text=True, timeout=30, check=True)
    pid = int(parent.stdout)

    def finished():
        found = read_status(Path("out"))
        return found if found and found.finished_at else None

    found = wait_for(finished)
    assert found.pid == pid and found.state == "ok"
