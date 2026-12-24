"""Structured tracing: every run is a tree of spans you can save, inspect and replay.

    run "agent:lead"            the whole task
      model                     one model call (tokens, stop reason, latency)
      tool "delegate"           a tool call (input, output, error, latency)
        run "agent:researcher"  a sub-agent started by that tool
          model ...

Traces are plain JSON (`Tracer.to_json`). `viewer.html` renders one as an
interactive timeline. The format is deliberately close to OpenTelemetry spans
(id, parent, name, kind, start, end, attributes) so it maps over easily.
"""
from __future__ import annotations

import itertools
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

TRACE_VERSION = 1


@dataclass
class Span:
    id: int
    parent: int | None
    name: str
    kind: str                 # "run", "model", "tool", "plan", "reflect", "step"
    start: float
    end: float | None = None
    attrs: dict = field(default_factory=dict)
    status: str = "ok"        # "ok" or "error"

    def to_dict(self, t0):
        return {"id": self.id, "parent": self.parent, "name": self.name, "kind": self.kind,
                "start_ms": round((self.start - t0) * 1000, 3),
                "end_ms": round(((self.end or self.start) - t0) * 1000, 3),
                "status": self.status, "attrs": self.attrs}


class Tracer:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.spans: list[Span] = []
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.t0 = clock()

    def start(self, name, kind, parent=None, **attrs) -> Span:
        with self._lock:
            span = Span(next(self._ids), parent.id if isinstance(parent, Span) else parent, name, kind, self.clock(), attrs=dict(attrs))
            self.spans.append(span)
        return span

    def end(self, span: Span, status="ok", **attrs):
        span.attrs.update(attrs)
        span.status = status
        span.end = self.clock()

    @contextmanager
    def span(self, name, kind, parent=None, **attrs):
        s = self.start(name, kind, parent, **attrs)
        try:
            yield s
        except BaseException as e:
            self.end(s, "error", error=f"{type(e).__name__}: {e}")
            raise
        else:
            if s.end is None:
                self.end(s)

    def children(self, span):
        sid = span.id if isinstance(span, Span) else span
        return [s for s in self.spans if s.parent == sid]

    def to_dict(self, meta=None):
        return {"version": TRACE_VERSION, "meta": meta or {}, "spans": [s.to_dict(self.t0) for s in self.spans]}

    def to_json(self, path=None, meta=None):
        text = json.dumps(self.to_dict(meta), indent=1, default=_safe)
        if path:
            with open(path, "w") as f:
                f.write(text)
        return text

    def totals(self):
        """Token and call counts over the whole trace."""
        out = {"model_calls": 0, "tool_calls": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0}
        for s in self.spans:
            if s.kind == "model":
                out["model_calls"] += 1
                out["input_tokens"] += s.attrs.get("input_tokens", 0)
                out["output_tokens"] += s.attrs.get("output_tokens", 0)
            elif s.kind == "tool":
                out["tool_calls"] += 1
                out["tool_errors"] += s.status == "error"
        return out


def _safe(o):
    if hasattr(o, "model_dump"):
        return o.model_dump(exclude_none=True)
    return str(o)


def load_trace(path_or_text):
    text = path_or_text
    if not str(path_or_text).lstrip().startswith("{"):
        with open(path_or_text) as f:
            text = f.read()
    data = json.loads(text)
    if data.get("version") != TRACE_VERSION:
        raise ValueError(f"unsupported trace version {data.get('version')}")
    return data
