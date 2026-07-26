"""
Phase 4: FastAPI layer exposing the already-computed scoring/analysis
(src/scoring/, src/analysis.py) as JSON for dashboard/, plus serving the
dashboard's static files so one `uvicorn` command runs everything.

Scoped to each model's own latest run_id automatically (src/store.py's
latest_run_id_per_model) - score_run()'s own docstring warns that omitting
run_ids scores every row ever stored, silently double-counting a model's
run_index across separate invocations (see src/scoring/scorer.py). A single
GLOBAL latest run_id isn't enough either: Phase 5 ran three new paid models
in their own invocation, separate from the original four, so "the current
picture" is the union of each model's own most recent complete attempt, not
just whichever invocation happened last overall - see
latest_run_id_per_model()'s docstring for why a naive global-latest would
silently drop every model not touched by the newest invocation.

Every response is graceful, not crashing, for the states this project's
data actually has: no benchmark run yet (empty DB), an unknown model name,
and a model whose backend failed on most of its calls (gemma) - the last of
these is reported via `insufficient_data` + null metrics, matching Phase 3's
principle that a sparse sample must never render as a misleadingly precise
number (see INSUFFICIENT_DATA_THRESHOLD in src/scoring/scorer.py).
"""

from collections import Counter
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.runner import load_config, load_dataset
from src.scoring import FIELDS, build_scored_calls, score_run
from src.scoring.scorer import INSUFFICIENT_DATA_THRESHOLD
from src.store import fetch_all, latest_run_id_per_model

CONFIG_PATH = "config/config.yaml"
_config = load_config(CONFIG_PATH)

# Module-level, not captured-by-closure: tests monkeypatch these two
# attributes (src.api.DB_PATH / src.api.DATASET_PATH) to point at a
# temp fixture DB before constructing a TestClient, so route handlers must
# read them at call time rather than baking them into a closure at import.
DB_PATH = _config.get("store", {}).get("db_path", "results/runs.db")
DATASET_PATH = _config["dataset_path"]
CONFIGURED_MODELS: list[str] = _config.get("models", [])

DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"

app = FastAPI(title="LLM Eval Harness Dashboard API")


def _null_if_insufficient(m: dict[str, Any], value: Any) -> Any:
    return None if m["insufficient_data"] else value


def _serialize_model(model: str, m: dict[str, Any], run_id: str) -> dict[str, Any]:
    """One /api/models row. Every graded metric is null (not a computed
    number) when insufficient_data - n/cost/latency stay real since they're
    legitimately observed from whatever calls did succeed. run_id is THIS
    model's own latest run_id, not necessarily the same one every other
    model in the response used (see latest_run_id_per_model)."""
    consistency = m["consistency"]
    return {
        "model": model,
        "run_id": run_id,
        "n": m["num_calls"],
        "num_attempted": m["num_attempted"],
        "num_api_errors": m["num_api_errors"],
        "insufficient_data": m["insufficient_data"],
        "json_validity_rate": _null_if_insufficient(m, m["json_validity_rate"]),
        "overall_accuracy": _null_if_insufficient(m, m["overall_accuracy"]),
        "easy_accuracy": _null_if_insufficient(m, m["easy_accuracy"]),
        "hard_accuracy": _null_if_insufficient(m, m["hard_accuracy"]),
        "per_field_f1": _null_if_insufficient(m, m["per_field_f1"]),
        "per_field_accuracy": _null_if_insufficient(m, m["per_field_accuracy"]),
        "consistency_agreement": _null_if_insufficient(m, consistency["agreement_rate"]),
        "consistency": _null_if_insufficient(m, {
            "num_examples": consistency["num_examples"],
            "mean_correct_fraction": consistency["mean_correct_fraction"],
            "std_correct_fraction": consistency["std_correct_fraction"],
            "distribution": consistency["distribution"],
            "num_calls_excluded_as_api_errors": consistency["num_calls_excluded_as_api_errors"],
        }),
        # Cost/latency are real regardless of insufficient_data - they're
        # computed only over calls that actually happened, not diluted or
        # invented for the ones that errored.
        "cost_per_1k_calls": m["cost_per_1k_calls"],
        "latency_p50_ms": m["latency_p50_ms"],
        "latency_p95_ms": m["latency_p95_ms"],
    }


def _load_latest_metrics() -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Returns ({model: its own latest run_id}, {model: its metrics}).
    Unioning every model's own latest run_id (rather than one global
    latest) is what keeps a partial invocation like Phase 5's three-paid-
    models-only run from silently dropping every other model - see
    latest_run_id_per_model()'s docstring."""
    per_model_run_id = latest_run_id_per_model(DB_PATH)
    if not per_model_run_id:
        return {}, {}
    run_ids = sorted(set(per_model_run_id.values()))
    return per_model_run_id, score_run(DB_PATH, DATASET_PATH, run_ids=run_ids)


def _latest_generated_at(per_model_run_id: dict[str, str]) -> Optional[str]:
    if not per_model_run_id:
        return None
    rows = fetch_all(DB_PATH)
    relevant_run_ids = set(per_model_run_id.values())
    timestamps = [
        r["timestamp"] for r in rows
        if r.get("timestamp") and r["run_id"] in relevant_run_ids
    ]
    return max(timestamps) if timestamps else None


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    per_model_run_id, metrics_by_model = _load_latest_metrics()
    dataset = load_dataset(DATASET_PATH)
    return {
        "run_ids": per_model_run_id,
        "latest_generated_at": _latest_generated_at(per_model_run_id),
        "num_examples": len(dataset),
        "fields": FIELDS,
        "models": [
            _serialize_model(model, m, per_model_run_id[model])
            for model, m in metrics_by_model.items()
        ],
    }


@app.get("/api/tags")
def get_tags() -> dict[str, Any]:
    per_model_run_id, metrics_by_model = _load_latest_metrics()
    all_tags = sorted({
        tag for m in metrics_by_model.values() for tag in m["per_tag_accuracy"]
    })
    return {
        "run_ids": per_model_run_id,
        "tags": all_tags,
        "models": [
            {
                "model": model,
                "insufficient_data": m["insufficient_data"],
                "per_tag_accuracy": _null_if_insufficient(
                    m, {tag: m["per_tag_accuracy"].get(tag) for tag in all_tags}
                ),
            }
            for model, m in metrics_by_model.items()
        ],
    }


@app.get("/api/model/{model}/failures")
def get_model_failures(model: str) -> dict[str, Any]:
    if model not in CONFIGURED_MODELS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown model '{model}'. Configured models: {CONFIGURED_MODELS}.",
        )

    run_id = latest_run_id_per_model(DB_PATH).get(model)
    if run_id is None:
        return {
            "model": model, "run_id": None, "num_calls": 0, "num_attempted": 0,
            "insufficient_data": True, "num_failures": 0, "failures": [],
            "note": "No benchmark run recorded yet.",
        }

    rows = [
        r for r in fetch_all(DB_PATH, run_id=run_id) if r["provider"] == model
    ]
    dataset = load_dataset(DATASET_PATH)
    ground_truth = {ex["id"]: ex for ex in dataset}
    calls = build_scored_calls(rows, ground_truth)

    attempted = [c for c in calls if not c.is_api_error]
    insufficient = bool(calls) and (len(attempted) / len(calls)) < INSUFFICIENT_DATA_THRESHOLD

    failures = sorted(
        (c for c in attempted if not c.is_fully_correct),
        key=lambda c: (c.example_id, c.run_index),
    )

    # Total attempted runs per example (not just failing ones) - lets the
    # dashboard report "failed 2/3 runs" instead of just "2 failures", since
    # a failures-only list can't tell a 2/2 example from a 2/3 one.
    attempts_per_example = Counter(c.example_id for c in attempted)

    return {
        "model": model,
        "run_id": run_id,
        "num_calls": len(calls),
        "num_attempted": len(attempted),
        "insufficient_data": insufficient,
        "num_failures": len(failures),
        "attempts_per_example": dict(attempts_per_example),
        "failures": [
            {
                "example_id": c.example_id,
                "run_index": c.run_index,
                "tags": c.tags,
                "difficulty": c.difficulty,
                "is_valid": c.is_valid,
                "input_text": c.input_text,
                "raw_response_text": c.raw_response_text,
                "expected_output": c.normalized_expected,
                "predicted_output": c.normalized_predicted,
                "field_correct": c.field_correct,
            }
            for c in failures
        ],
    }


@app.get("/")
def index() -> FileResponse:
    return FileResponse(DASHBOARD_DIR / "index.html")


app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR)), name="dashboard")
