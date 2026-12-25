"""What the last crawl learned about each page, so the next one can skip unchanged pages."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def header_value(value: object) -> str | None:
    """``value`` if it can be sent back in a request header unchanged, else None."""
    if isinstance(value, str) and value == value.strip() != "" and value.isascii() and value.isprintable():
        return value
    return None


def _valid(entry: object) -> bool:
    if not isinstance(entry, dict) or not {"etag", "last_modified", "links"} <= entry.keys():
        return False
    links = entry["links"]
    return (all(entry[k] is None or header_value(entry[k]) for k in ("etag", "last_modified"))
            and isinstance(links, list) and all(isinstance(link, str) for link in links)
            and isinstance(entry.get("content_hash"), (str, type(None))))


class CrawlCache:
    """``{url: {etag, last_modified, links}}``, plus the ``content_hash`` of the page's document.

    The hash ties the validators to one document: they are not sent when the stored document
    is a different one, e.g. after a crash between writing the documents and the cache.
    The file also records its folder, and is ignored if it is found in another one.
    """

    def __init__(self, entries: dict[str, dict] | None = None):
        self.entries: dict[str, dict] = entries or {}

    @classmethod
    def load(cls, path: Path) -> CrawlCache:
        """Read a saved cache. A missing, damaged or foreign file gives an empty one."""
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, ValueError, RecursionError) as exc:
            log.warning("ignoring unreadable %s: %s", path, exc)
            return cls()
        folder = str(path.parent.resolve())
        if not isinstance(data, dict) or not all(
                _valid(entry) and entry.get("folder") == folder for entry in data.values()):
            log.warning("ignoring %s: wrong shape, or written for another folder", path)
            return cls()
        return cls({url: {k: v for k, v in entry.items() if k != "folder"}
                    for url, entry in data.items()})

    def save(self, path: Path) -> None:
        """Write atomically (temp file + rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        folder = str(path.parent.resolve())
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({url: {**entry, "folder": folder}
                                   for url, entry in self.entries.items()}), encoding="utf-8")
        os.replace(tmp, path)
