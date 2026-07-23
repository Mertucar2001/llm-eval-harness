"""
Phase 1 smoke test: the fake pipeline runs end-to-end, offline, and
produces one result per (example, model, run). No network access is
exercised anywhere in this test - if it ever tries to make one, that's a
bug in the fake adapter, not a flaky test.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runner import load_config, load_dataset, run_benchmark

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def test_dry_run_produces_one_result_per_example():
    config = load_config(str(CONFIG_PATH))
    dataset = load_dataset(config["dataset_path"])

    results = run_benchmark(config, dry_run=True)

    expected_count = len(dataset) * len(config["models"]) * config.get("n_runs", 1)
    assert len(results) == expected_count
    assert len(dataset) > 0


def test_every_result_has_the_expected_shape():
    config = load_config(str(CONFIG_PATH))
    results = run_benchmark(config, dry_run=True)

    required_keys = {
        "example_id", "model", "run_index", "input", "expected_output",
        "tags", "raw_text", "parsed_output", "parse_error",
        "input_tokens", "output_tokens", "latency_ms",
    }
    for r in results:
        assert required_keys.issubset(r.keys())
        # The fake adapter always emits valid JSON, so parsing must
        # succeed for every single result.
        assert r["parse_error"] is None
        assert isinstance(r["parsed_output"], dict)
        assert r["latency_ms"] > 0
