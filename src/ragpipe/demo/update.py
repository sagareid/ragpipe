"""The Update tab: start an index update in the background and follow it.

The update is ``ragpipe run`` in its own session, so it goes on when the browser or the page
is closed; its state is read from ``run_status.json``. The only deletion the page can ask for
is a large one the user approves, for exactly the count shown.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from ragpipe.config import Config, load_config
from ragpipe.indexing.pipeline import Shrink, check_shrink
from ragpipe.indexing.stores import check_index_ready
from ragpipe.observability import scrub
from ragpipe.runs import RunStatus, read_status, start_update

REFRESH_S = 2
STALE_DAYS = 5
LOG_LINES = 40
RETRY_CHECK_S = 30
COUNT_NAMES = {"index_added": "added", "index_skipped": "skipped", "index_deleted": "deleted"}


@dataclass
class Launch:
    """An update this server started."""

    process: subprocess.Popen
    log: Path
    config: Path
    previous: str | None  # the run_id in the status file before it started


# Shared by all browser sessions. One entry per output folder.
LAUNCHES: dict[Path, Launch] = {}
SHRINKS: dict[tuple, tuple[float, Shrink | None, str | None]] = {}
_LOCK = threading.Lock()


def _busy(out: Path) -> bool:
    launch = LAUNCHES.get(out.resolve())
    if launch is not None and launch.process.poll() is None:
        return True
    status = read_status(out)
    return status is not None and status.state == "running"


def _start(config: Path, out: Path, approve_count: int | None) -> None:
    """A button's callback. Checked again under the lock: another tab may have clicked."""
    with _LOCK:
        if _busy(out):
            return
        previous = read_status(out)
        try:
            process, log = start_update(config, approve_count=approve_count)
        except Exception as exc:
            st.session_state[f"failed {config}"] = scrub(f"{type(exc).__name__}: {exc}")
            return
        st.session_state.pop(f"failed {config}", None)
        LAUNCHES[out.resolve()] = Launch(process, log, config,
                                         previous.run_id if previous else None)


def _log_end(path: Path) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(max(0, handle.seek(0, os.SEEK_END) - 65536))
            text = handle.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return scrub(f"the log cannot be read: {exc}")
    # Scrubbed before it is cut, so that no part of a key is left over.
    return "\n".join(scrub(text).splitlines()[-LOG_LINES:])[-4000:]


def _show_log(path: Path) -> None:
    st.text(f"End of {path}:")
    st.code(_log_end(path), language=None, wrap_lines=True)


def _age_days(when: str) -> int | None:
    try:
        return (datetime.now(timezone.utc) - datetime.fromisoformat(when)).days
    except (ValueError, TypeError):
        return None


def _show_status(cfg: Config, status: RunStatus) -> None:
    if status.state == "running":
        st.info("An update is running.")
        st.text(f"run {status.run_id}\nstarted {status.started_at}")
        return
    if status.state == "interrupted":
        st.warning("The last run was interrupted: it never finished. You can start a new one.")
        st.text(f"run {status.run_id}\nstarted {status.started_at}")
        return
    if status.state == "ok":
        st.success("The last update succeeded.")
    else:
        st.error("The last update did not succeed, so the index may be older than this.")
    st.text(f"run {status.run_id}\nfinished {status.finished_at}\nexit code {status.exit_code}")
    if status.counts:
        st.text("\n".join(f"{COUNT_NAMES.get(name, name)}: {count}"
                          for name, count in status.counts.items()))
    if status.errors:
        st.text("Warnings and errors:")
        st.code("\n".join(scrub(f"{e['stage']}: {e['message']}") for e in status.errors),
                language=None, wrap_lines=True)
    age = _age_days(status.finished_at)
    if (age is not None and age >= STALE_DAYS and cfg.vector_store is not None
            and cfg.vector_store.provider == "pinecone"):
        st.warning(f"The last update finished {age} days ago. A free Pinecone index is archived "
                   "after 7 days without activity.")


def _shrink(config: Path, cfg: Config, status: RunStatus) -> tuple[Shrink | None, str | None]:
    """``check_shrink``, once per run and state of the chunks: it can ask Pinecone."""
    try:
        found = (cfg.output_dir / "chunks.jsonl").stat()
        chunks = (found.st_mtime_ns, found.st_size)
    except OSError:
        chunks = None
    key = (str(config), status.run_id, chunks)
    known = SHRINKS.get(key)
    if known and (known[2] is None or time.monotonic() - known[0] < RETRY_CHECK_S):
        return known[1], known[2]
    try:
        shrink, problem = check_shrink(cfg, cfg.output_dir), None
    except Exception as exc:
        shrink, problem = None, scrub(f"{type(exc).__name__}: {exc}")
    SHRINKS[key] = (time.monotonic(), shrink, problem)
    return shrink, problem


def _approval(number: int, config: Path, cfg: Config, status: RunStatus, off: bool) -> None:
    refused = status.state == "failed" and any(e["stage"] == "index_failed" for e in status.errors)
    if not refused or cfg.vector_store is None:
        return
    shrink, problem = _shrink(config, cfg, status)
    if problem:
        st.text("The size of the deletion cannot be checked:")
        st.code(problem, language=None, wrap_lines=True)
    if shrink is None:
        return
    st.warning("A large deletion needs your approval.")
    st.text(f"namespace {shrink.namespace}: {shrink.recorded} chunks recorded, "
            f"{shrink.new} after the update")
    if shrink.new == 0:
        st.text("There are no chunks to index. Deleting everything is never approved; check "
                "the sources.")
        return
    st.button(f"Approve: keep exactly {int(shrink.new)} chunks", key=f"approve_{number}",
              on_click=_start, args=(config, cfg.output_dir, shrink.new), disabled=off)


def _render(number: int, config: Path) -> None:
    st.subheader(f"Update {number + 1}")
    st.text(str(config))
    try:
        cfg = load_config(config)
    except Exception as exc:
        st.error("This config cannot be read:")
        st.code(scrub(f"{type(exc).__name__}: {exc}"), language=None, wrap_lines=True)
        return
    out = cfg.output_dir
    st.text(f"output folder: {out}")
    launch = LAUNCHES.get(out.resolve())
    # The process before the status: once it has ended, the status read next is its last.
    code = launch.process.poll() if launch else None
    status = read_status(out)
    ours = bool(launch and status and status.pid == launch.process.pid
                and status.run_id != launch.previous)
    if launch and not ours and code is not None:
        if (status.run_id if status else None) != launch.previous:
            launch = None  # another run since
    mine = launch is not None and launch.config == config

    reasons = []
    if cfg.vector_store is not None:
        try:
            check_index_ready(cfg)
        except Exception as exc:
            reasons.append(scrub(str(exc)))
    else:
        st.text("No vector_store in this config: the update loads and chunks, and indexes nothing.")
    busy = _busy(out)
    if reasons:
        st.warning("Updating is off:")
        st.code("\n".join(reasons), language=None, wrap_lines=True)
    st.button("Update now", key=f"update_{number}", on_click=_start, args=(config, out, None),
              disabled=bool(reasons) or busy)
    if failed := st.session_state.get(f"failed {config}"):
        st.error("The update could not be started:")
        st.code(failed, language=None, wrap_lines=True)

    if mine and not ours and code is None:
        st.info("The update is starting.")
        _show_log(launch.log)
    elif mine and not ours and code != 0:
        st.error("The update you started ended without recording a run.")
        st.text(f"exit code {code}")
        _show_log(launch.log)
    if status is None:
        st.text("No update has been recorded for this folder yet.")
        return
    _show_status(cfg, status)
    if mine and ours and (status.state == "running" or status.exit_code in (2, 3)):
        _show_log(launch.log)
    if not busy:
        _approval(number, config, cfg, status, bool(reasons))


@st.fragment(run_every=REFRESH_S)
def _live(configs: list[Path]) -> None:
    for number, config in enumerate(configs):
        _render(number, config)


def render_update_tab(configs: list[Path]) -> None:
    st.caption("Each button runs `ragpipe run` with that config file as it is: --set and "
               "--strategy given to `ragpipe demo` do not apply to updates. An update goes on "
               "if you close the browser or stop the page. Nothing runs by itself.")
    _live(configs)
