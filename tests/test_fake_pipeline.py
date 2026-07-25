"""
Dry-run smoke test: the fake pipeline runs end-to-end, offline, through the
full Phase 2 pipeline (cache, store, cost) and produces one result per
(example, model, run). No network access is exercised anywhere in this
test - if it ever tries to make one, that's a bug in the fake adapter or the
dry-run wiring, not a flaky test.
"""

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache import ResponseCache, make_cache_key
from src.runner import load_config, load_dataset, run_benchmark
from src.store import fetch_all
from src.tasks.parts_extraction import build_prompt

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


def test_dry_run_cost_is_always_zero_even_with_paid_model_pricing(tmp_path):
    """Regression test: config/config.yaml now has real (Phase 5) nonzero
    pricing.yaml entries for its paid model ids. --dry-run still resolves
    model_id to that same real id even though FakeAdapter answered, so
    without excluding fake-adapter calls from compute_cost(), a dry run
    would compute a fictitious cost from FakeAdapter's token counts against
    a real per-token price - breaking --dry-run's documented "zero cost"
    guarantee. Uses the real config.yaml (via _dry_run_config), not a
    synthetic one, so this fails if a future price/model gets added without
    the fake-adapter cost guard covering it."""
    config = _dry_run_config(tmp_path)
    with open("config/pricing.yaml", encoding="utf-8") as f:
        pricing = yaml.safe_load(f)
    assert any(p.get("input_per_million", 0) > 0 for p in pricing.values()), (
        "this test only proves anything if at least one configured model has real pricing"
    )

    summary = run_benchmark(config, dry_run=True)

    assert summary["total_cost_usd"] == 0.0
    assert all(r["cost_usd"] == 0.0 for r in summary["results"])


def test_dry_run_cannot_overwrite_a_real_cache_entry(tmp_path):
    """Regression test for the incident this fix targets: --dry-run forces
    every configured model through FakeAdapter, but make_cache_key still
    hashes the REAL model_id, so a dry-run's fake output for model_name=
    "groq" computes the exact same cache key a real groq call would use.
    Seed a real-looking cache entry at that exact key, run a dry-run over
    the same cache dir, and assert the real entry survives byte-for-byte -
    proving the fake/real cache split (src/runner.py's real_cache/fake_cache)
    makes the collision structurally impossible, not just unlikely."""
    config = _dry_run_config(tmp_path)
    dataset = load_dataset(config["dataset_path"])
    example = dataset[0]
    prompt = build_prompt(example["input"])

    groq_model_id = config["providers"]["groq"]["model"]
    gen = config["generation"]
    real_key = make_cache_key(
        "groq", groq_model_id, gen["temperature"], gen["max_tokens"],
        prompt, example["input"], 0,
    )
    real_cache = ResponseCache(config["cache"]["dir"])
    real_sentinel = {
        "text": "REAL-DATA-SENTINEL", "input_tokens": 1, "output_tokens": 1,
        "latency_ms": 1.0, "raw": {"adapter": "groq", "model": groq_model_id},
    }
    real_cache.set(real_key, real_sentinel)

    run_benchmark(config, dry_run=True)

    # The dry run must not have touched the real entry sitting at the key
    # a real groq call would also use.
    assert real_cache.get(real_key) == real_sentinel
    # The dry run's own fake output must have been cached somewhere else
    # entirely - proving this isn't "skip caching for fake", it's isolated.
    fake_cache_dir = Path(config["cache"]["dir"]) / "fake"
    assert fake_cache_dir.is_dir()
    assert len(list(fake_cache_dir.glob("*.json"))) > 0
