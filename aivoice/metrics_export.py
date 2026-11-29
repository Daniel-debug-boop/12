"""Prometheus-format export of the in-process metrics.

`logs/metrics.jsonl` is for a human reading one machine. A customer running this
in a call centre needs the same numbers in their own dashboards, next to their
p95 for everything else. This module exposes the existing :class:`Metrics`
reservoir in the Prometheus text exposition format over a loopback HTTP server;
nothing is sent anywhere unless the operator asks for it.

Design notes
------------
* Loopback by default: the endpoint is unauthenticated, so binding it to a
  public interface is an explicit choice (`runtime.metrics_http = 0.0.0.0:9100`)
  and warns when it happens.
* Gauges, not histograms: the reservoir is already a bounded sample, so
  exporting p50/p90/p95 as labelled gauges is honest and cheap. Counters are
  exported as `*_total`.
"""

from __future__ import annotations

import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .metrics import Metrics

if sys.version_info >= (3, 11):
    from typing import Self
else:  # pragma: no cover - Python 3.10
    from typing_extensions import Self

log = logging.getLogger(__name__)

PREFIX = "aivoice"
_QUANTILES = (("0.5", "p50_ms"), ("0.9", "p90_ms"), ("0.95", "p95_ms"), ("1.0", "max_ms"))


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def parse_address(address: str) -> tuple[str, int]:
    """Parse `host:port` (host may be omitted). Raises ValueError on nonsense."""
    host, _, port = address.strip().rpartition(":")
    host = host or "127.0.0.1"
    if not port.isdigit():
        raise ValueError(f"metrics address must be host:port, got {address!r}")
    number = int(port)
    # 0 means "any free port" and is what tests use; the bound port is read back.
    if not 0 <= number <= 65535:
        raise ValueError(f"metrics port out of range: {number}")
    return host, number


def render(metrics: Metrics, *, prefix: str = PREFIX) -> str:
    """Render the current snapshot in the Prometheus text exposition format."""
    lines = [
        f"# TYPE {prefix}_stage_duration_ms gauge",
        f"# TYPE {prefix}_stage_samples_total gauge",
        f"# TYPE {prefix}_events_total counter",
    ]
    for stage in sorted(metrics.names()):
        stats = metrics.stats(stage)
        label = _label(stage)
        for quantile, attr in _QUANTILES:
            value = getattr(stats, attr)
            lines.append(
                f'{prefix}_stage_duration_ms{{stage="{label}",quantile="{quantile}"}} {value:.3f}'
            )
        lines.append(f'{prefix}_stage_samples_total{{stage="{label}"}} {stats.count}')
    for event, count in sorted(metrics.counters().items()):
        lines.append(f'{prefix}_events_total{{event="{_label(event)}"}} {count}')
    return "\n".join(lines) + "\n"


def _handler(metrics: Metrics):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?")[0] not in ("/metrics", "/"):
                self.send_error(404, "not found")
                return
            body = render(metrics).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args) -> None:  # keep the audio log clean
            log.debug("metrics http: " + fmt, *args)

    return Handler


class MetricsServer:
    """Serve `/metrics` from a background thread; stop it when the run ends."""

    def __init__(self, metrics: Metrics, address: str = "127.0.0.1:9100") -> None:
        self.metrics = metrics
        host, port = parse_address(address)
        self.host, self.port = host, port
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> str:
        return f"{self.host}:{self.port}"

    def start(self) -> MetricsServer:
        if self.host not in ("127.0.0.1", "localhost", "::1"):
            log.warning(
                "metrics endpoint is bound to %s: it is unauthenticated; "
                "prefer 127.0.0.1 unless a firewall restricts it",
                self.host,
            )
        self._server = ThreadingHTTPServer((self.host, self.port), _handler(self.metrics))
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="aivoice-metrics", daemon=True
        )
        self._thread.start()
        log.info("metrics available at http://%s/metrics", self.address)
        return self

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=2)

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


__all__ = ["PREFIX", "MetricsServer", "parse_address", "render"]
