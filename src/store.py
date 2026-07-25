"""
SQLite persistence for every model call the runner makes. One row per
(model x example x run_index), written immediately after the call completes
(success or failure) so a halted run (budget cap, Ctrl-C) never loses rows
that already happened.
"""

import sqlite3
from pathlib import Path
from typing import Any, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    model_version TEXT,
    temperature REAL,
    example_id TEXT NOT NULL,
    run_index INTEGER NOT NULL,
    input_text TEXT NOT NULL,
    prompt_template_hash TEXT NOT NULL,
    dataset_hash TEXT NOT NULL,
    raw_response_text TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    cost_usd REAL,
    latency_ms REAL,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    error TEXT
);
"""

_COLUMNS = [
    "run_id", "timestamp", "provider", "model", "model_version", "temperature",
    "example_id", "run_index", "input_text", "prompt_template_hash",
    "dataset_hash", "raw_response_text", "input_tokens", "output_tokens",
    "cost_usd", "latency_ms", "cache_hit", "error",
]


def init_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(_SCHEMA)


def insert_call(db_path: str, row: dict[str, Any]) -> int:
    """Writes one row. Opens and closes its own connection so callers never
    need to hold a shared connection open (and so this stays safe to call
    from a script that also queries the DB back mid-run)."""
    values = [row.get(col) for col in _COLUMNS]
    if "cache_hit" in row:
        cache_idx = _COLUMNS.index("cache_hit")
        values[cache_idx] = 1 if row["cache_hit"] else 0

    placeholders = ", ".join("?" for _ in _COLUMNS)
    columns_sql = ", ".join(_COLUMNS)
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            f"INSERT INTO runs ({columns_sql}) VALUES ({placeholders})", values
        )
        conn.commit()
        return cursor.lastrowid


def fetch_all(db_path: str, run_id: Optional[str] = None) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        if run_id is not None:
            cursor = conn.execute(
                "SELECT * FROM runs WHERE run_id = ? ORDER BY id", (run_id,)
            )
        else:
            cursor = conn.execute("SELECT * FROM runs ORDER BY id")
        return [dict(r) for r in cursor.fetchall()]


def latest_run_id(db_path: str) -> Optional[str]:
    """The run_id of the most recently inserted row overall, or None for an
    empty/not-yet-created DB. Fine for "is there any data at all", but NOT
    for "give me the current picture" once different invocations cover
    different models - see latest_run_id_per_model()."""
    if not Path(db_path).exists():
        return None
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute("SELECT run_id FROM runs ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
        return row[0] if row else None


def latest_run_id_per_model(db_path: str) -> dict[str, str]:
    """Maps each provider to the run_id of ITS most recently inserted row.

    Phase 3/5 both re-ran only a subset of configured models in a given
    invocation (a partial gemma retry; Phase 5's three new paid models run
    separately from the original four) - a single global latest_run_id()
    would then only cover whichever models happened to be in the MOST
    RECENT invocation, silently dropping every other model's data from any
    view that scopes to "the latest run". This is what the API/dashboard
    should use instead: each model's own newest complete attempt, unioned
    together. Passing the union of these run_ids to score_run() as run_ids=
    is still safe against score_run()'s documented double-counting risk,
    because each provider's rows only ever appear under ITS OWN latest
    run_id within that union - never under another model's."""
    if not Path(db_path).exists():
        return {}
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            SELECT provider, run_id FROM runs r1
            WHERE id = (SELECT MAX(id) FROM runs r2 WHERE r2.provider = r1.provider)
            """
        )
        return {row[0]: row[1] for row in cursor.fetchall()}


def cumulative_cost(db_path: str, run_id: str) -> float:
    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0) FROM runs WHERE run_id = ?",
            (run_id,),
        )
        return cursor.fetchone()[0]
