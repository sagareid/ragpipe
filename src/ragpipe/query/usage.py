"""The requests sent to Gemini, one JSON line each, and the daily cap on them.

A line holds the time, the model and the token counts, and nothing else. It is written
*before* the request is sent, so a request that fails or is interrupted still counts, and
filled in with the token counts afterwards. The file itself is locked while it is read and
written, so processes sharing a folder neither lose lines nor pass the cap.

A day is a calendar day in UTC.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterator


class CapReached(RuntimeError):
    """No more requests may be sent today."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _line(time: str, model: str | None, input_tokens: int | None,
          output_tokens: int | None) -> bytes:
    return json.dumps({"time": time, "model": model, "input_tokens": input_tokens,
                       "output_tokens": output_tokens}).encode("utf-8")


def _day_of(line: bytes) -> date | None:
    """The UTC day of a line, or None when the line is damaged."""
    try:
        when = datetime.fromisoformat(json.loads(line.decode("utf-8"))["time"])
        return None if when.tzinfo is None else when.astimezone(timezone.utc).date()
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        return None


def _count(content: bytes, today: date, modified: date) -> int:
    """Requests sent ``today``.

    A damaged line is counted too, or damage would raise the cap. It is taken to be from the
    day of the next readable line, or else of the file's last change.
    """
    following, count = modified, 0
    for line in reversed(content.split(b"\n")):
        if line.strip():
            day = _day_of(line)
            following = day or following
            count += following == today
    return count


class UsageLog:
    def __init__(self, path: Path, cap: int, now: Callable[[], datetime] = _now):
        self.path = Path(path)
        self.cap = cap
        self._clock = now
        self._pending = threading.local()  # the line each thread's request is waiting on

    @contextmanager
    def _locked(self) -> Iterator[int]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)  # which also releases the lock

    def _read(self, fd: int) -> tuple[bytes, int]:
        """The content, and how many of its requests are today's."""
        modified = datetime.fromtimestamp(os.fstat(fd).st_mtime, timezone.utc).date()
        content = b""
        while piece := os.pread(fd, 1 << 20, len(content)):
            content += piece
        return content, _count(content, self._clock().astimezone(timezone.utc).date(), modified)

    def _append(self, fd: int, content: bytes, line: bytes) -> int:
        """Add ``line`` and return where it starts. A cut-off last line is closed first."""
        if content and not content.endswith(b"\n"):
            line, offset = b"\n" + line, len(content) + 1
        else:
            offset = len(content)
        os.pwrite(fd, line + b"\n", len(content))
        return offset

    def remaining(self) -> int:
        """How many requests may still be sent today."""
        if not self.path.exists():
            return self.cap
        with self._locked() as fd:
            return max(0, self.cap - self._read(fd)[1])

    def check(self, model: str | None = None) -> None:
        """Count one request that is about to be sent, or raise ``CapReached``."""
        time = self._clock().astimezone(timezone.utc).isoformat()
        # Padded, so that the token counts can later be written over the same bytes, also when
        # the model is named only then.
        width = len(_line(time, model or "x" * 128, 10**12, 10**12))
        line = _line(time, model, None, None).ljust(width)
        with self._locked() as fd:
            content, used = self._read(fd)
            if used >= self.cap:
                raise CapReached(
                    f"the daily request cap of {self.cap} is reached ({used} requests today in "
                    f"{self.path}); it resets at 00:00 UTC, or raise llm.daily_request_cap")
            self._pending.line = (self._append(fd, content, line), width, time)

    def record(self, model: str, input_tokens: int | None, output_tokens: int | None) -> None:
        """Fill in the line of the request last checked, with None for an unknown count."""
        pending = getattr(self._pending, "line", None)
        self._pending.line = None
        with self._locked() as fd:
            if pending is not None:
                offset, width, time = pending
                line = _line(time, model, input_tokens, output_tokens)
                if len(line) <= width:
                    os.pwrite(fd, line.ljust(width), offset)
                return
            time = self._clock().astimezone(timezone.utc).isoformat()
            self._append(fd, self._read(fd)[0], _line(time, model, input_tokens, output_tokens))
