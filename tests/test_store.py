import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.store import cumulative_cost, fetch_all, init_db, insert_call, latest_run_id_per_model


def _row(**overrides):
    row = {
        "run_id": "run-1",
        "timestamp": "2026-07-23T00:00:00+00:00",
        "provider": "groq",
        "model": "llama-3.3-70b-versatile",
        "model_version": "llama-3.3-70b-versatile",
        "temperature": 0.0,
        "example_id": "ex1",
        "run_index": 0,
        "input_text": "some listing text",
        "prompt_template_hash": "abc123",
        "dataset_hash": "def456",
        "raw_response_text": '{"category": "brake disc"}',
        "input_tokens": 42,
        "output_tokens": 7,
        "cost_usd": 0.0,
        "latency_ms": 123.4,
        "cache_hit": False,
        "error": None,
    }
    row.update(overrides)
    return row


def test_init_db_creates_schema(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    assert Path(db_path).exists()
    # Calling again must not raise (idempotent CREATE TABLE IF NOT EXISTS).
    init_db(db_path)


def test_insert_and_fetch_round_trip(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row())

    rows = fetch_all(db_path)
    assert len(rows) == 1
    assert rows[0]["provider"] == "groq"
    assert rows[0]["input_tokens"] == 42
    assert rows[0]["cache_hit"] == 0
    assert rows[0]["error"] is None


def test_fetch_all_filters_by_run_id(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row(run_id="run-a"))
    insert_call(db_path, _row(run_id="run-b"))

    assert len(fetch_all(db_path)) == 2
    assert len(fetch_all(db_path, run_id="run-a")) == 1


def test_error_row_is_stored_not_raised(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row(
        raw_response_text=None, input_tokens=0, output_tokens=0,
        error="groq: HTTP 404 calling model 'bad-id': not found",
    ))

    rows = fetch_all(db_path)
    assert rows[0]["error"] is not None


def test_latest_run_id_per_model_survives_a_model_subset_rerun(tmp_path):
    """The exact Phase 5 scenario: run-1 covers groq+fake together, then a
    later run-2 covers only a third, new model (paid_model) - groq/fake are
    never touched again. Each provider must keep pointing at its OWN latest
    run_id, not collapse to whichever run_id happened last overall."""
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row(run_id="run-1", provider="groq"))
    insert_call(db_path, _row(run_id="run-1", provider="fake"))
    insert_call(db_path, _row(run_id="run-2", provider="paid_model"))

    mapping = latest_run_id_per_model(db_path)
    assert mapping == {"groq": "run-1", "fake": "run-1", "paid_model": "run-2"}


def test_latest_run_id_per_model_picks_the_newer_of_two_runs_for_same_provider(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row(run_id="run-old", provider="groq"))
    insert_call(db_path, _row(run_id="run-new", provider="groq"))

    assert latest_run_id_per_model(db_path)["groq"] == "run-new"


def test_latest_run_id_per_model_empty_db_returns_empty_dict(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    assert latest_run_id_per_model(db_path) == {}


def test_cumulative_cost_sums_per_run(tmp_path):
    db_path = str(tmp_path / "runs.db")
    init_db(db_path)
    insert_call(db_path, _row(run_id="run-x", cost_usd=0.01))
    insert_call(db_path, _row(run_id="run-x", cost_usd=0.02))
    insert_call(db_path, _row(run_id="run-y", cost_usd=100.0))

    assert cumulative_cost(db_path, "run-x") == 0.03
