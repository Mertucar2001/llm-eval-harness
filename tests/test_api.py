"""
FastAPI endpoint tests via TestClient, fully offline: build a tiny fixture
SQLite DB + dataset, point src.api's module-level DB_PATH/DATASET_PATH/
CONFIGURED_MODELS at them (route handlers read these as globals at call
time - see src/api.py's docstring - so monkeypatching works), and hit the
routes. No network, no dependency on the real results/runs.db.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

import src.api as api
from src.store import init_db, insert_call

CORRECT_JSON = '{"category":"c","brand":"b","part_number":null,"condition":"new","language":"en"}'
WRONG_JSON = '{"category":"WRONG","brand":"b","part_number":null,"condition":"new","language":"en"}'


def _row(**overrides):
    row = {
        "run_id": "run-latest",
        "timestamp": "2026-07-25T12:00:00+00:00",
        "provider": "good_model",
        "model": "good-model-id",
        "model_version": None,
        "temperature": 0.0,
        "example_id": "ex1",
        "run_index": 0,
        "input_text": "some listing text",
        "prompt_template_hash": "hash",
        "dataset_hash": "hash",
        "raw_response_text": CORRECT_JSON,
        "input_tokens": 10,
        "output_tokens": 5,
        "cost_usd": 0.0,
        "latency_ms": 100.0,
        "cache_hit": False,
        "error": None,
    }
    row.update(overrides)
    return row


def _write_dataset(path: Path):
    examples = [
        {"id": "ex1", "input": "listing 1", "expected_output": {
            "category": "c", "brand": "b", "part_number": None,
            "condition": "new", "language": "en",
        }, "tags": ["easy"]},
        {"id": "ex2", "input": "listing 2", "expected_output": {
            "category": "c", "brand": "b", "part_number": None,
            "condition": "new", "language": "en",
        }, "tags": ["brand_trap"]},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")


@pytest.fixture
def client(tmp_path, monkeypatch):
    """A TestClient wired to an isolated, empty-schema DB + 2-example
    dataset. Tests populate the DB themselves via insert_call."""
    db_path = tmp_path / "runs.db"
    dataset_path = tmp_path / "dataset.jsonl"
    init_db(str(db_path))
    _write_dataset(dataset_path)

    monkeypatch.setattr(api, "DB_PATH", str(db_path))
    monkeypatch.setattr(api, "DATASET_PATH", str(dataset_path))
    monkeypatch.setattr(api, "CONFIGURED_MODELS", ["good_model", "bad_model"])

    return TestClient(api.app), db_path


def test_models_empty_db_returns_empty_list_not_500(client):
    c, _ = client
    r = c.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert data["run_ids"] == {}
    assert data["models"] == []


def test_models_healthy_and_sparse_models_flagged_correctly(client):
    c, db_path = client
    # good_model: 3/3 real, correct calls on ex1.
    for i in range(3):
        insert_call(str(db_path), _row(provider="good_model", run_index=i, raw_response_text=CORRECT_JSON))
    # bad_model: 1 real call, 2 API errors on ex1 - insufficient_data.
    insert_call(str(db_path), _row(provider="bad_model", run_index=0, raw_response_text=CORRECT_JSON))
    for i in (1, 2):
        insert_call(str(db_path), _row(
            provider="bad_model", run_index=i, error="HTTP 429: rate limited",
            raw_response_text=None, cost_usd=0.0, latency_ms=0.0,
        ))

    data = c.get("/api/models").json()
    by_model = {m["model"]: m for m in data["models"]}

    good = by_model["good_model"]
    assert good["insufficient_data"] is False
    assert good["n"] == 3
    assert good["overall_accuracy"] == 1.0
    assert good["consistency_agreement"] == 1.0

    bad = by_model["bad_model"]
    assert bad["insufficient_data"] is True
    assert bad["num_attempted"] == 1
    # Every graded metric must be null, not a misleadingly precise number.
    assert bad["overall_accuracy"] is None
    assert bad["json_validity_rate"] is None
    assert bad["per_field_f1"] is None
    assert bad["consistency_agreement"] is None
    # Cost/latency are real - computed only over the one call that happened
    # (the 2 error rows are excluded from the percentile, not zero-filled).
    assert bad["latency_p50_ms"] == 100.0


def test_models_scopes_to_latest_run_id_per_model(client):
    """The exact double-counting bug score_run()'s docstring warns about
    (src/scoring/scorer.py): an older run_id's rows must not bleed into the
    latest run's numbers for the SAME model."""
    c, db_path = client
    insert_call(str(db_path), _row(
        run_id="run-old", timestamp="2026-07-20T00:00:00+00:00",
        provider="good_model", run_index=0, raw_response_text=WRONG_JSON,
    ))
    for i in range(3):
        insert_call(str(db_path), _row(
            run_id="run-new", timestamp="2026-07-25T00:00:00+00:00",
            provider="good_model", run_index=i, raw_response_text=CORRECT_JSON,
        ))

    data = c.get("/api/models").json()
    assert data["run_ids"]["good_model"] == "run-new"
    good = next(m for m in data["models"] if m["model"] == "good_model")
    assert good["n"] == 3  # not 4 - the older run's row is excluded
    assert good["run_id"] == "run-new"


def test_models_combines_disjoint_models_from_separate_invocations(client):
    """The actual Phase 5 regression: three paid models get run in their own
    invocation (run-paid), entirely separate from the original models' run
    (run-original) - a naive single global "latest run_id" would only see
    run-paid and silently drop good_model's data from the response. Both
    must appear, each scored from its own run."""
    c, db_path = client
    insert_call(str(db_path), _row(
        run_id="run-original", timestamp="2026-07-20T00:00:00+00:00",
        provider="good_model", run_index=0, raw_response_text=CORRECT_JSON,
    ))
    insert_call(str(db_path), _row(
        run_id="run-paid", timestamp="2026-07-25T00:00:00+00:00",
        provider="bad_model", run_index=0, raw_response_text=CORRECT_JSON,
    ))

    data = c.get("/api/models").json()
    by_model = {m["model"]: m for m in data["models"]}
    assert set(by_model) == {"good_model", "bad_model"}
    assert data["run_ids"] == {"good_model": "run-original", "bad_model": "run-paid"}


def test_tags_endpoint_shape_and_insufficient_flag(client):
    c, db_path = client
    insert_call(str(db_path), _row(provider="good_model", example_id="ex2", run_index=0, raw_response_text=CORRECT_JSON))
    insert_call(str(db_path), _row(
        provider="bad_model", run_index=0, error="HTTP 429", raw_response_text=None,
        cost_usd=0.0, latency_ms=0.0,
    ))

    data = c.get("/api/tags").json()
    assert "brand_trap" in data["tags"]
    by_model = {m["model"]: m for m in data["models"]}
    assert by_model["good_model"]["per_tag_accuracy"]["brand_trap"] == 1.0
    assert by_model["bad_model"]["insufficient_data"] is True
    assert by_model["bad_model"]["per_tag_accuracy"] is None


def test_failures_unknown_model_returns_404(client):
    c, _ = client
    r = c.get("/api/model/nonexistent/failures")
    assert r.status_code == 404


def test_failures_no_run_yet_is_graceful_not_500(client):
    c, _ = client
    r = c.get("/api/model/good_model/failures")
    assert r.status_code == 200
    data = r.json()
    assert data["failures"] == []
    assert data["run_id"] is None


def test_failures_returns_wrong_examples_with_input_and_predicted(client):
    c, db_path = client
    insert_call(str(db_path), _row(
        provider="good_model", example_id="ex1", run_index=0,
        input_text="Bremsscheibe, neu", raw_response_text=WRONG_JSON,
    ))
    insert_call(str(db_path), _row(
        provider="good_model", example_id="ex2", run_index=0, raw_response_text=CORRECT_JSON,
    ))

    data = c.get("/api/model/good_model/failures").json()
    assert data["num_failures"] == 1
    failure = data["failures"][0]
    assert failure["example_id"] == "ex1"
    assert failure["input_text"] == "Bremsscheibe, neu"
    assert failure["expected_output"]["category"] == "c"
    assert failure["predicted_output"]["category"] == "wrong"  # normalized lowercase
    assert failure["field_correct"]["category"] is False
    assert failure["field_correct"]["brand"] is True


def test_index_serves_dashboard_html(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "LLM Eval Harness" in r.text


def test_dashboard_static_assets_are_served(client):
    c, _ = client
    r_js = c.get("/dashboard/app.js")
    r_css = c.get("/dashboard/style.css")
    assert r_js.status_code == 200
    assert r_css.status_code == 200
