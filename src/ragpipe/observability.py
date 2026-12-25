"""Langfuse tracing for command-line runs.

``langfuse`` is imported only when the config has an ``observability`` block and the keys
are set. Nothing here may fail a run: problems become one warning.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterator

from ragpipe.config import Config, ObservabilityConfig

log = logging.getLogger(__name__)

KEY_VARS = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
# Values removed from everything sent. The Langfuse public key is an identifier, not a secret.
SECRET_VARS = ("LANGFUSE_SECRET_KEY", "PINECONE_API_KEY", "GOOGLE_API_KEY")
MASKED = "[masked]"
# Loggers the SDK reports export failures on.
SDK_LOGGERS = ("langfuse", "opentelemetry.exporter.otlp.proto.http.trace_exporter",
               "opentelemetry.sdk._shared_internal")


@dataclass
class Tracer:
    callbacks: list = field(default_factory=list)
    client: Any = None


class _OneWarning(logging.Filter):
    """Lets the first warning or error through and drops the rest."""

    seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return True
        first, self.seen = not self.seen, True
        return first


_one_warning = _OneWarning()


def reset_warnings() -> None:
    _one_warning.seen = False


def _warn(message: str, *args: Any) -> None:
    """One warning per process, shared by this module and the SDK's loggers."""
    if not _one_warning.seen:
        _one_warning.seen = True
        log.warning(message, *args)


def scrub(text: str) -> str:
    for name in SECRET_VARS:
        value = os.environ.get(name, "").strip()  # keys are used without the spaces around them
        if len(value) >= 8:
            text = text.replace(value, MASKED)
    return text


def _mask_content(*, data: Any, **_: Any) -> Any:
    """Keep the shape, numbers and flags; hide every string and unknown object."""
    if data is None or isinstance(data, (bool, int, float)):
        return data
    if isinstance(data, dict):
        return {key: _mask_content(data=value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [_mask_content(data=value) for value in data]
    return MASKED


def _mask_secrets(*, params: Any) -> Any:
    """Export-stage pass over every span attribute (the SDK's ``mask_otel_spans``)."""
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch

    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return scrub(value)
        if isinstance(value, (list, tuple)):
            return [clean(item) for item in value]
        return value

    patches = {}
    for identifier, span in params.spans.items():
        changed = {key: clean(value) for key, value in span.attributes.items()
                   if isinstance(value, (str, list, tuple))}
        patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


def _connect(cfg: ObservabilityConfig) -> Tracer:
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    for name in SDK_LOGGERS:
        logging.getLogger(name).addFilter(_one_warning)

    class Handler(CallbackHandler):
        # Error messages bypass the SDK's mask and also become the OpenTelemetry status.
        def _get_error_level_and_status_message(self, error: BaseException):
            level, message = super()._get_error_level_and_status_message(error)
            if not cfg.capture_content:
                return level, f"{type(error).__name__}: {MASKED}"
            return level, scrub(message)

    client = Langfuse(environment=cfg.environment,
                      mask=None if cfg.capture_content else _mask_content,
                      mask_otel_spans=_mask_secrets)
    if not client.auth_check():
        raise ConnectionError("authentication check failed")
    return Tracer(callbacks=[Handler(public_key=os.environ["LANGFUSE_PUBLIC_KEY"])],
                  client=client)


@contextmanager
def tracing(cfg: Config, name: str, tags: list[str]) -> Iterator[Tracer]:
    """Trace the LangChain runs given ``Tracer.callbacks``; flush on exit, errors included."""
    settings = cfg.observability
    if settings is None:
        yield Tracer()
        return
    missing = [var for var in KEY_VARS if not os.environ.get(var)]
    if missing:
        _warn("Langfuse tracing is off: %s not set", " and ".join(missing))
        yield Tracer()
        return

    tracer, attributes = Tracer(), nullcontext()
    try:
        tracer = _connect(settings)
        from langfuse import propagate_attributes
        attributes = propagate_attributes(trace_name=name, tags=list(tags))
    except ImportError:
        _warn("Langfuse tracing is off: run pip install -e '.[observability]'")
        tracer = Tracer()
    except Exception as exc:
        _warn("Langfuse tracing is off: cannot reach Langfuse or keys rejected (%s)",
              type(exc).__name__)
        tracer = Tracer()

    try:
        with attributes:
            yield tracer
    finally:
        if tracer.client is not None:
            try:
                tracer.client.flush()
            except Exception as exc:
                _warn("Langfuse flush failed, the trace may be incomplete (%s)",
                      type(exc).__name__)
