"""The status of the last ``ragpipe run`` or ``index``, and starting one in the background.

The status is ``{output_dir}/run_status.json``. It is written only by a command-line run that
holds the ``output_lock`` of that folder, and replaced atomically. Nothing here schedules
anything: a run starts only when a person asks for it.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Callable, Iterator, Literal
from uuid import uuid4

import typer

from ragpipe.observability import scrub

log = logging.getLogger(__name__)

STATUS_FILE = "run_status.json"
LOG_DIR = Path("data") / "logs"  # relative to the caller's working directory
_PROC = Path("/proc")


@dataclass
class RunStatus:
    run_id: str
    pid: int
    started_at: str  # ISO 8601, UTC
    finished_at: str | None
    exit_code: int | None
    counts: dict[str, int]
    errors: list[dict]  # {"stage": ..., "message": ...}, warnings included
    # Boot id and start time of the process, to tell it from a later one with the same pid.
    # None where /proc is missing.
    process_start: str | None = None

    @property
    def state(self) -> Literal["running", "ok", "failed", "interrupted"]:
        """``interrupted``: the run never finished and its process is gone.

        It is judged when asked. A run that ended just after this status was read looks
        interrupted until the status is read again.
        """
        if self.finished_at is not None:
            return "ok" if self.exit_code == 0 else "failed"
        return "running" if _alive(self.pid, self.process_start) else "interrupted"


def _stat(pid: int) -> list[str] | None:
    """The fields of /proc/{pid}/stat from the state on, or None if they cannot be read."""
    try:
        text = (_PROC / str(pid) / "stat").read_text(errors="replace")
    except OSError:
        return None
    return text.rpartition(")")[2].split()  # the name before it can hold spaces and brackets


def _process_start(pid: int) -> str | None:
    stat = _stat(pid)
    if stat is None or len(stat) < 20:
        return None
    try:
        boot = (_PROC / "sys" / "kernel" / "random" / "boot_id").read_text().strip()
    except OSError:
        return None
    return f"{boot}:{stat[19]}"  # field 22, the start time in clock ticks since boot


def _exited_child(pid: int) -> bool:
    """Whether ``pid`` is an exited child of this process. Does not reap it."""
    if not hasattr(os, "waitid"):
        return False
    try:
        return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except OSError:  # not a child
        return False


def _alive(pid: int, process_start: str | None) -> bool:
    """Whether the process that wrote the status still runs.

    Without /proc only the pid can be checked, so a reused pid counts as alive.
    """
    if pid <= 0:  # os.kill would signal a whole group
        return False
    try:
        os.kill(pid, 0)  # signal 0 only checks
    except (ProcessLookupError, OverflowError):
        return False
    except PermissionError:
        pass  # another user's process
    stat = _stat(pid)
    if stat and stat[0] in ("Z", "X"):
        return False
    if _exited_child(pid):
        return False
    started = _process_start(pid)
    return process_start is None or started is None or started == process_start


def write_status(out_dir: Path, status: RunStatus) -> None:
    """Replace the status file atomically. The caller must hold ``output_lock(out_dir)``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{STATUS_FILE}.{uuid4().hex}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(asdict(status), fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, out_dir / STATUS_FILE)
    finally:
        tmp.unlink(missing_ok=True)


def _is(value: object, kind: type) -> bool:
    return isinstance(value, kind) and not isinstance(value, bool)


def _well_shaped(s: RunStatus) -> bool:
    finished = s.finished_at is not None
    return (_is(s.run_id, str) and _is(s.pid, int) and _is(s.started_at, str)
            and (not finished or _is(s.finished_at, str))
            and (_is(s.exit_code, int) if finished else s.exit_code is None)
            and isinstance(s.counts, dict) and all(_is(n, int) for n in s.counts.values())
            and isinstance(s.errors, list)
            and all(isinstance(e, dict) and _is(e.get("stage"), str)
                    and _is(e.get("message"), str) for e in s.errors)
            and (s.process_start is None or _is(s.process_start, str)))


def read_status(out_dir: Path) -> RunStatus | None:
    """The last status, or None if the file is missing, damaged or wrongly shaped."""
    try:
        data = json.loads((Path(out_dir) / STATUS_FILE).read_text(encoding="utf-8"))
        status = RunStatus(**{f.name: data[f.name] for f in fields(RunStatus)})
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return status if _well_shaped(status) else None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _outcome(exc: BaseException) -> tuple[int, str | None]:
    """The exit code the command line gives for ``exc``, and what to say about it."""
    if isinstance(exc, KeyboardInterrupt):
        return 130, "stopped by Ctrl+C"  # Typer's code for it
    if isinstance(exc, SystemExit):
        code = exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    else:
        code = getattr(exc, "exit_code", None)  # typer.Exit
        if code is None:
            code = 1
        else:
            exc = exc.__context__  # the error that was turned into this exit
    if exc is None:
        return code, None
    if isinstance(exc, typer.Abort):
        return code, "no answer to the approval question; nothing was deleted"
    text = str(exc)
    return code, f"{type(exc).__name__}: {text}" if text else type(exc).__name__


class _Recorder:
    def __init__(self, out_dir: Path, run_id: str, progress: Callable[[], dict]):
        self.out_dir, self.progress, self.state = out_dir, progress, None
        self.status = RunStatus(run_id, os.getpid(), _now(), None, None, {}, [],
                                _process_start(os.getpid()))

    def report(self, state: dict) -> None:
        """The final graph state. Without it, ``progress`` is asked how far the run got."""
        self.state = state

    def write(self) -> None:
        try:
            write_status(self.out_dir, self.status)
        except Exception as exc:  # the run matters more than its status
            log.warning("could not write the run status: %s", scrub(str(exc)))

    def finish(self, code: int, message: str | None) -> None:
        counts, errors = {}, []
        try:
            state = self.state if self.state is not None else self.progress()
            counts = dict(state.get("counts", {}))
            errors = [{"stage": e["stage"], "message": scrub(e["message"])}
                      for e in state.get("errors", [])]
        except Exception as exc:
            log.warning("could not read how far the run got: %s", scrub(str(exc)))
        if message is not None:
            errors.append({"stage": "run", "message": scrub(message)})
        self.status.finished_at, self.status.exit_code = _now(), code
        self.status.counts, self.status.errors = counts, errors
        self.write()


@contextmanager
def recorded_run(out_dir: Path, run_id: str, progress: Callable[[], dict]) -> Iterator[_Recorder]:
    """Keep the status of the run made inside. Use only while holding ``output_lock(out_dir)``.

    Every way out gets a final state. SIGTERM writes it and ends the process with code 143
    at once, without waiting for the running step. SIGKILL or a power cut leaves no final
    state, which reads as ``interrupted``.
    """
    recorder = _Recorder(Path(out_dir), run_id, progress)

    def terminated(signum, frame):
        try:
            recorder.finish(128 + signum, "stopped by SIGTERM")
        finally:
            with suppress(Exception):
                sys.stdout.flush()
                sys.stderr.flush()
            os._exit(128 + signum)  # an exception could be held back or caught by a library

    previous = None
    if (threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL):
        previous = signal.signal(signal.SIGTERM, terminated)
    try:
        recorder.write()
        try:
            yield recorder
        except BaseException as exc:
            recorder.finish(*_outcome(exc))
            raise
        else:
            recorder.finish(0, None)
    finally:
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)


def _log_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _new_log() -> tuple[Path, IO[str]]:
    """A log file that did not exist, so two updates never share one."""
    folder = LOG_DIR.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    stamp, number = _log_stamp(), 1
    while True:
        path = folder / (f"run-{stamp}.log" if number == 1 else f"run-{stamp}-{number}.log")
        try:
            return path, path.open("x", encoding="utf-8")
        except FileExistsError:
            number += 1


def start_update(config: Path, approve_count: int | None = None) -> tuple[subprocess.Popen, Path]:
    """Start ``ragpipe run``, or with a count ``ragpipe index --approve-count``, on its own.

    The process runs in the caller's working directory, in its own session, so it survives
    the caller. Its output goes to the returned log file.

    It writes its status only once it holds the lock, so for a moment the status file still
    holds the previous run, or nothing. Read the status before calling this. The new run's
    status is the one whose ``pid`` is ``process.pid`` and whose ``run_id`` differs from the
    one read before (a pid alone can be one reused from an old run). Until then:
    ``process.poll() is None`` means it has just started; otherwise it ended without a status,
    for example on a bad config (exit 2) or a busy folder (exit 3), and the log says why.
    """
    if approve_count is not None and approve_count < 1:
        raise ValueError(f"approve_count must be at least 1, got {approve_count}")
    command = [sys.executable, "-m", "ragpipe.cli"]
    if approve_count is None:
        command += ["run", "-c", str(config)]
    else:
        command += ["index", "-c", str(config), "--approve-count", str(approve_count)]
    path, handle = _new_log()
    with handle:  # the child keeps its own copy
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    threading.Thread(target=process.wait, daemon=True).start()  # reap it when it ends
    return process, path
