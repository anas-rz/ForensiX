"""Zero-overhead OpenTelemetry tracing wrapper.

Uses ``opentelemetry.trace`` when installed and configured; otherwise provides a
lightweight no-op span context manager so core installs need no extra dependency.
"""

from __future__ import annotations

import contextlib
from typing import Any

try:
    from opentelemetry import trace as _otel_trace  # type: ignore[import-not-found]
except ImportError:
    _otel_trace = None


class _NoopSpan:
    def set_attribute(self, key: str, value: Any) -> None:
        pass


@contextlib.contextmanager
def start_span(name: str, attributes: dict[str, Any] | None = None):
    if _otel_trace is None:
        yield _NoopSpan()
        return
    tracer = _otel_trace.get_tracer("forensix.server")
    with tracer.start_as_current_span(name) as span:
        if attributes:
            for k, v in attributes.items():
                if v is not None:
                    span.set_attribute(k, v if isinstance(v, (bool, int, float, str)) else str(v))
        yield span
