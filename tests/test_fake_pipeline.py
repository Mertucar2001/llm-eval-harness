"""
Dry-run smoke test: the fake pipeline runs end-to-end, offline, through the
full Phase 2 pipeline (cache, store, cost) and produces one result per
(example, model, run). No network access is exercised anywhere in this
test - if it ever tries to make one, that's a bug in the fake adapter or the
dry-run wiring, not a flaky test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runner import load_config, load_dataset, run_benchmark
from src.store import fetch_all

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def _dry_run_config(tmp_path):
    config = load_config(str(CONFIG_PATH))
    config["store"] = {"db_path": str(tmp_path / "runs.db")}
    config["cache"] = {"dir": str(tmp_path / "cache"), "enabled": True}
    return config


def test_dry_run_produces_one_result_per_example(tmp_path):
    config = _dry_run_config(tmp_path)
    dataset = load_dataset(config["dataset_path"])

    summary = run_benchmark(config, dry_run=True)

    expected_count = len(dataset) * len(config["models"]) * config.get("n_runs", 1)
    assert len(summary["results"]) == expected_count
    assert len(dataset) > 0
    assert summary["halted_reason"] is None


def test_every_result_has_the_expected_shape(tmp_path):
    config = _dry_run_config(tmp_path)
    summary = run_benchmark(config, dry_run=True)

    required_keys = {
        "example_id", "provider", "model", "run_index", "input_text",
        "expected_output", "tags", "raw_response_text", "parsed_output",
        "parse_error", "input_tokens", "output_tokens", "latency_ms",
        "cost_usd", "cache_hit", "error",
    }
    for r in summary["results"]:
        assert required_keys.issubset(r.keys())
        # The fake adapter always emits valid JSON, so parsing must
        # succeed for every single result.
        assert r["parse_error"] is None
        assert r["error"] is None
        assert isinstance(r["parsed_output"], dict)
        assert r["latency_ms"] > 0
        assert r["cost_usd"] == 0.0


def test_dry_run_persists_rows_to_sqlite(tmp_path):
    config = _dry_run_config(tmp_path)
    summary = run_benchmark(config, dry_run=True)

    rows = fetch_all(config["store"]["db_path"], run_id=summary["run_id"])
    assert len(rows) == len(summary["results"])


def test_dry_run_second_call_is_served_from_cache(tmp_path):
    config = _dry_run_config(tmp_path)
    run_benchmark(config, dry_run=True)
    summary2 = run_benchmark(config, dry_run=True)

    assert all(r["cache_hit"] for r in summary2["results"])
