"""Structured JSON logs (stderr - stdout belongs to the stdio transport) and Prometheus metrics."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import defaultdict

from .config import settings

log = logging.getLogger("meridian")


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        out = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(r.created)) + f".{int(r.msecs):03d}Z",
            "level": r.levelname.lower(),
            "logger": r.name,
            "msg": r.getMessage(),
        }
        out.update(getattr(r, "fields", {}))
        if r.exc_info:
            out["exc"] = self.formatException(r.exc_info)
        return json.dumps(out, default=str)


_configured = False


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(JsonFormatter())
    log.handlers[:] = [h]
    log.setLevel(settings().log_level)
    log.propagate = False
    _configured = True


def event(msg: str, level: int = logging.INFO, exc_info=None, **fields) -> None:
    log.log(level, msg, extra={"fields": fields}, exc_info=exc_info)


# ---- metrics ----------------------------------------------------------------------------------------------
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: dict[tuple[str, str], int] = defaultdict(int)  # (tool, outcome)
        self.hist: dict[str, list[int]] = defaultdict(lambda: [0] * (len(BUCKETS) + 1))
        self.sum: dict[str, float] = defaultdict(float)
        self.counters: dict[str, int] = defaultdict(int)
        self.started = time.time()

    def observe(self, tool: str, outcome: str, seconds: float) -> None:
        with self._lock:
            self.calls[(tool, outcome)] += 1
            h = self.hist[tool]
            for i, b in enumerate(BUCKETS):
                if seconds <= b:
                    h[i] += 1
            h[-1] += 1
            self.sum[tool] += seconds

    def inc(self, name: str) -> None:
        with self._lock:
            self.counters[name] += 1

    def render(self, gauges: dict[str, float] | None = None) -> str:
        lines = [
            "# HELP meridian_tool_calls_total MCP tool calls by outcome (ok, tool_error, denied, rate_limited, error).",
            "# TYPE meridian_tool_calls_total counter",
        ]
        with self._lock:
            for (tool, outcome), n in sorted(self.calls.items()):
                lines.append(f'meridian_tool_calls_total{{tool="{tool}",outcome="{outcome}"}} {n}')
            lines += [
                "# HELP meridian_tool_duration_seconds Tool latency.",
                "# TYPE meridian_tool_duration_seconds histogram",
            ]
            for tool, h in sorted(self.hist.items()):
                for i, b in enumerate(BUCKETS):
                    lines.append(f'meridian_tool_duration_seconds_bucket{{tool="{tool}",le="{b}"}} {h[i]}')
                lines.append(f'meridian_tool_duration_seconds_bucket{{tool="{tool}",le="+Inf"}} {h[-1]}')
                lines.append(f'meridian_tool_duration_seconds_sum{{tool="{tool}"}} {self.sum[tool]:.6f}')
                lines.append(f'meridian_tool_duration_seconds_count{{tool="{tool}"}} {h[-1]}')
            for name, n in sorted(self.counters.items()):
                lines += [f"# TYPE meridian_{name}_total counter", f"meridian_{name}_total {n}"]
        lines += ["# TYPE meridian_uptime_seconds gauge", f"meridian_uptime_seconds {time.time() - self.started:.0f}"]
        for k, v in (gauges or {}).items():
            lines += [f"# TYPE meridian_{k} gauge", f"meridian_{k} {v}"]
        return "\n".join(lines) + "\n"


metrics = Metrics()
