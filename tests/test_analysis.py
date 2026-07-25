"""
Tests that the trade-off table / consistency detail actually surface the
insufficient_data flag as text, not just that the flag is computed correctly
(that part is covered in tests/test_scorer.py). Builds real ScoredCall/
metrics via the scorer so this exercises the same path analyze.py does.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import (
    build_tradeoff_rows, format_consistency_detail, format_tradeoff_table,
)
from src.scoring.scorer import aggregate_model_metrics, build_scored_calls


def _row(**overrides):
    row = {
        "provider": "test_model",
        "model": "test-model-id",
        "example_id": "ex1",
        "run_index": 0,
        "raw_response_text": (
            '{"category":"c","brand":"b","part_number":null,'
            '"condition":"new","language":"en"}'
        ),
        "cost_usd": 0.0,
        "latency_ms": 100.0,
        "error": None,
        "input_text": "some listing text",
    }
    row.update(overrides)
    return row


def _dataset():
    return {"ex1": {
        "id": "ex1",
        "expected_output": {
            "category": "c", "brand": "b", "part_number": None,
            "condition": "new", "language": "en",
        },
        "tags": [],
    }}


def _metrics_for(rows, provider):
    calls = build_scored_calls([{**r, "provider": provider} for r in rows], _dataset())
    return aggregate_model_metrics(calls)


def test_tradeoff_table_marks_insufficient_model_na_not_a_number():
    healthy_rows = [_row(run_index=i) for i in range(3)]
    sparse_rows = [
        _row(run_index=0),
        _row(run_index=1, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
        _row(run_index=2, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
    ]
    metrics_by_model = {
        "healthy": _metrics_for(healthy_rows, "healthy"),
        "sparse": _metrics_for(sparse_rows, "sparse"),
    }
    table = format_tradeoff_table(build_tradeoff_rows(metrics_by_model))

    assert "100.0%" in table  # healthy model's real accuracy/consistency
    sparse_line = [line for line in table.splitlines() if line.startswith("sparse ")][0]
    assert "N/A*" in sparse_line
    assert "100.0%" not in sparse_line  # no misleading trivial-agreement number
    assert "sparse: insufficient data - only 1/3 call(s)" in table


def test_consistency_detail_distinguishes_insufficient_from_no_data():
    sparse_rows = [
        _row(run_index=0),
        _row(run_index=1, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
        _row(run_index=2, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
    ]
    no_data_rows = [
        _row(run_index=i, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0)
        for i in range(3)
    ]
    metrics_by_model = {
        "sparse": _metrics_for(sparse_rows, "sparse"),
        "zero": _metrics_for(no_data_rows, "zero"),
    }
    detail = format_consistency_detail(metrics_by_model)

    assert "sparse: INSUFFICIENT DATA - only 1/3 call(s) succeeded" in detail
    assert "zero: NO DATA - every call was an API error" in detail
    # The sparse case must never render as a trivial 100% agreement number.
    assert "sparse: agreement=" not in detail
