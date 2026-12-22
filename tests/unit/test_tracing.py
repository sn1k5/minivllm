"""Trace context, bounded storage and DP ingestion tests (CPU-only)."""
import pytest

from src.metrics.tracing import (
    configure_rank,
    configure_tracing,
    drain_trace_events,
    ingest_trace_events,
    recent_traces,
    trace_context,
    trace_span,
    trace_summary,
)


@pytest.fixture(autouse=True)
def clean_trace_registry():
    configure_tracing(enabled=True, capacity=8)
    configure_rank(rank=0, tp_rank=0, pp_rank=0, dp_rank=0)
    drain_trace_events()
    yield
    drain_trace_events()


def test_span_inherits_step_request_and_rank_context():
    with trace_context(step_id=7, request_ids=[11, 12]):
        with trace_span("scheduler.schedule"):
            with trace_span("scheduler.waiting"):
                pass
    events = drain_trace_events()
    assert {event["stage"] for event in events} == {
        "scheduler.schedule", "scheduler.waiting",
    }
    for event in events:
        assert event["step_id"] == 7
        assert event["request_ids"] == [11, 12]
        assert event["status"] == "ok"
        assert event["duration_ms"] >= 0


def test_failed_span_records_error_and_reraises():
    with pytest.raises(RuntimeError, match="boom"):
        with trace_span("test.failure"):
            raise RuntimeError("boom")
    event = drain_trace_events()[0]
    assert event["status"] == "error"
    assert "boom" in event["attrs"]["error"]


def test_dp_events_can_be_ingested_and_filtered():
    ingest_trace_events([{
        "stage": "worker.execute_model", "duration_ms": 1.0, "status": "ok",
        "step_id": 3, "request_ids": [9], "rank": 0, "tp_rank": 0,
        "pp_rank": 0, "dp_rank": 1,
    }])
    assert recent_traces(step_id=3)[0]["dp_rank"] == 1
    assert trace_summary()["stages"]["worker.execute_model"]["count"] == 1
