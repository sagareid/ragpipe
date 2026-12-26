"""Make a document title readable, to put at the start of the chunks that are searched."""

from __future__ import annotations

from urllib.parse import unquote

MAX_LENGTH = 200


def clean_title(title: str) -> str:
    """``title`` as plain words, or ``""`` when no letter or digit is left.

    An address, or a path written with ``%2F``, keeps only its last part.
    """
    text = unquote(title)
    if title.lower().startswith(("http://", "https://")) or "%2f" in title.lower():
        text = text.rstrip("/").rsplit("/", 1)[-1]
    text = text.replace("_", " ").replace("-", " ")
    if " " not in title:
        text = text.replace("+", " ")
    text = " ".join(text.split())
    if len(text) > MAX_LENGTH:
        head = text[:MAX_LENGTH + 1]  # one more, to see whether a word ends at the limit
        text = head.rsplit(" ", 1)[0] if " " in head else text[:MAX_LENGTH]
    return text if any(c.isalnum() for c in text) else ""
