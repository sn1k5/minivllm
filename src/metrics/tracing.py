"""Low-overhead, dependency-free end-to-end tracing.

A trace is deliberately independent from Prometheus: counters answer "how much" while
span events answer "where did this step/request spend time".  The implementation is
safe for the API thread, the engine thread and (in separate processes) worker ranks.
"""
from __future__ import annotations

import atexit
import contextlib
import contextvars
import json
import os
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass(slots=True)
class TraceEvent:
    stage: str
    start_time: float
    duration_ms: float
    status: str = "ok"
    step_id: int | None = None
    request_ids: list[int] = field(default_factory=list)
    rank: int = 0
    tp_rank: int = 0
    pp_rank: int = 0
    dp_rank: int = 0
    attrs: dict[str, int | float | str | bool] = field(default_factory=dict)


@dataclass(slots=True)
class _Context:
    step_id: int | None = None
    request_ids: tuple[int, ...] = ()


_context: contextvars.ContextVar[_Context] = contextvars.ContextVar(
    "vllm_trace_context", default=_Context()
)


class TraceRegistry:
    """Process-local bounded event buffer with an optional JSONL sink."""

    def __init__(self) -> None:
        self.enabled = True
        self.capacity = 8192
        self._events: deque[TraceEvent] = deque(maxlen=self.capacity)
        self._lock = threading.Lock()
        self._rank = 0
        self._tp_rank = 0
        self._pp_rank = 0
        self._dp_rank = 0
        self._jsonl: Path | None = None
        self._write_lock = threading.Lock()

    def configure(
        self,
        *,
        enabled: bool = True,
        capacity: int = 8192,
        jsonl_path: str | None = None,
        rank: int | None = None,
        tp_rank: int | None = None,
        pp_rank: int | None = None,
        dp_rank: int | None = None,
    ) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            capacity = max(16, int(capacity))
            if capacity != self.capacity:
                self.capacity = capacity
                self._events = deque(self._events, maxlen=capacity)
            if rank is not None:
                self._rank = int(rank)
            if tp_rank is not None:
                self._tp_rank = int(tp_rank)
            if pp_rank is not None:
                self._pp_rank = int(pp_rank)
            if dp_rank is not None:
                self._dp_rank = int(dp_rank)
            if jsonl_path:
                path = Path(jsonl_path).expanduser()
                path.parent.mkdir(parents=True, exist_ok=True)
                self._jsonl = path

    def record(
        self,
        stage: str,
        started_ns: int,
        *,
        status: str = "ok",
        attrs: dict | None = None,
    ) -> TraceEvent | None:
        if not self.enabled:
            return None
        duration_ms = (time.perf_counter_ns() - started_ns) / 1_000_000
        from .metrics import metrics

        metrics.observe_stage(stage, duration_ms / 1000)
        ctx = _context.get()
        event = TraceEvent(
            stage=stage,
            start_time=time.time() - duration_ms / 1000,
            duration_ms=duration_ms,
            status=status,
            step_id=ctx.step_id,
            request_ids=list(ctx.request_ids),
            rank=self._rank,
            tp_rank=self._tp_rank,
            pp_rank=self._pp_rank,
            dp_rank=self._dp_rank,
            attrs=dict(attrs or {}),
        )
        with self._lock:
            self._events.append(event)
        if self._jsonl is not None:
            self._append_jsonl(event)
        return event

    def _append_jsonl(self, event: TraceEvent) -> None:
        try:
            line = json.dumps(asdict(event), ensure_ascii=False, separators=(",", ":"))
            with self._write_lock, self._jsonl.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            # Observability must never terminate inference (read-only FS, disk full...).
            pass

    def drain(self) -> list[dict]:
        with self._lock:
            events = list(self._events)
            self._events.clear()
        return [asdict(e) for e in events]

    def ingest(self, events: list[dict] | list[TraceEvent]) -> None:
        if not events:
            return
        converted = [
            e if isinstance(e, TraceEvent)
            else TraceEvent(**{"start_time": 0.0, **e})
            for e in events
        ]
        with self._lock:
            self._events.extend(converted)

    def recent(self, limit: int = 200, *, step_id: int | None = None) -> list[dict]:
        with self._lock:
            events = list(self._events)
        if step_id is not None:
            events = [e for e in events if e.step_id == step_id]
        return [asdict(e) for e in events[-max(0, min(limit, self.capacity)) :]]

    def summary(self) -> dict:
        with self._lock:
            events = list(self._events)
        stages: dict[str, dict] = {}
        for e in events:
            s = stages.setdefault(
                e.stage,
                {"count": 0, "errors": 0, "total_ms": 0.0, "max_ms": 0.0},
            )
            s["count"] += 1
            s["errors"] += int(e.status != "ok")
            s["total_ms"] += e.duration_ms
            s["max_ms"] = max(s["max_ms"], e.duration_ms)
        for s in stages.values():
            s["mean_ms"] = s["total_ms"] / max(1, s["count"])
        return {
            "events": len(events),
            "ranks": sorted({e.rank for e in events}),
            "stages": stages,
        }


registry = TraceRegistry()


def configure_tracing(**kwargs) -> None:
    registry.configure(**kwargs)


def configure_rank(*, rank: int, tp_rank: int = 0, pp_rank: int = 0, dp_rank: int = 0) -> None:
    registry.configure(rank=rank, tp_rank=tp_rank, pp_rank=pp_rank, dp_rank=dp_rank)


@contextlib.contextmanager
def trace_context(
    *, step_id: int | None = None, request_ids: list[int] | tuple[int, ...] = ()
) -> Iterator[None]:
    token = _context.set(_Context(step_id=step_id, request_ids=tuple(request_ids)))
    try:
        yield
    finally:
        _context.reset(token)


@contextlib.contextmanager
def trace_span(stage: str, **attrs) -> Iterator[None]:
    if not registry.enabled:
        yield
        return
    started = time.perf_counter_ns()
    status = "ok"
    try:
        yield
    except BaseException as exc:
        status = "error"
        attrs["error"] = str(exc)
        raise
    finally:
        registry.record(stage, started, status=status, attrs=attrs)


def drain_trace_events() -> list[dict]:
    return registry.drain()


def ingest_trace_events(events: list[dict]) -> None:
    registry.ingest(events)


def recent_traces(limit: int = 200, *, step_id: int | None = None) -> list[dict]:
    return registry.recent(limit, step_id=step_id)


def trace_summary() -> dict:
    return registry.summary()


def configure_from_env(prefix: str = "MINIVLLM") -> None:
    """Environment fallback for workers spawned without explicit CLI options."""
    enabled = os.environ.get(f"{prefix}_TRACE", "1").lower() not in {"0", "false", "off"}
    path = os.environ.get(f"{prefix}_TRACE_JSONL") or None
    capacity = int(os.environ.get(f"{prefix}_TRACE_CAPACITY", "8192"))
    registry.configure(enabled=enabled, capacity=capacity, jsonl_path=path)


@atexit.register
def _flush_at_exit() -> None:
    # Events are already in memory/JSONL; this hook intentionally does no blocking I/O.
    return None
