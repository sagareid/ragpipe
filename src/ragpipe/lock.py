"""One writer per output_dir, shared by the command line and the agent."""

from __future__ import annotations

import fcntl
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class BusyError(ValueError):
    pass


@contextmanager
def output_lock(output_dir: Path) -> Iterator[None]:
    """Exclusive, non-blocking lock so two callers never write the same output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / ".ragpipe.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise BusyError(f"output_dir {output_dir} is busy with another run; "
                            "retry later or use another output_dir") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextmanager
def output_locks(*output_dirs: Path) -> Iterator[None]:
    """Lock each folder once. A resumed run writes to its stored output_dir, which can differ."""
    distinct = {Path(folder).resolve(): folder for folder in output_dirs}
    if not distinct:
        yield
        return
    first, *rest = distinct.values()
    with output_lock(first), output_locks(*rest):
        yield
