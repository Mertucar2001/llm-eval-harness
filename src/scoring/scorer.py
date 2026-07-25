"""
Ties the rules (src/scoring/rules.py), schema validation
(src/scoring/validation.py), and metrics (src/scoring/metrics.py) together:
loads stored SQLite call rows + the dataset's ground truth, scores every
call, and aggregates per model into the numbers src/analysis.py's trade-off
table needs.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

from src.scoring.consistency import consistency_report
from src.scoring.metrics import accuracy, multiclass_f1, percentile
from src.scoring.rules import FIELDS, difficulty, normalize_extraction
from src.scoring.validation import validate_extraction
from src.store import fetch_all

# A model whose backend failed on most of its scheduled calls (a persistent
# capacity-constrained free tier, not a handful of transient blips) doesn't
# have enough real samples for its accuracy/consistency numbers to mean the
# same thing as a fully-sampled model's - e.g. "100% agreement" from 1-2
# surviving calls per example looks identical in the table to genuine 3/3
# agreement from a healthy backend, but isn't comparable. Below this success
# rate, aggregate_model_metrics flags the model instead of reporting numbers
# that look precise but rest on a fraction of the intended sample.
INSUFFICIENT_DATA_THRESHOLD = 0.5


@dataclass
class ScoredCall:
    provider: str  # config.yaml `models:` entry, e.g. "openrouter_gemma"
    model: str  # actual provider-side model id
    example_id: str
    run_index: int
    tags: list[str]
    difficulty: str  # "easy" | "hard"
    is_api_error: bool  # adapter-level failure (Phase 2's `error` column)
    is_valid: bool  # parseable JSON matching the schema
    normalized_predicted: Optional[dict[str, Any]]  # None unless is_valid
    normalized_expected: dict[str, Any]  # always available (ground truth)
    field_correct: dict[str, bool]  # empty unless is_valid
    is_fully_correct: bool  # all 5 fields correct; only True if is_valid
    cost_usd: float
    latency_ms: float
    # Unused by aggregate_model_metrics/consistency - carried through only so
    # the API's per-model failures drill-down can show input/output without
    # re-joining SQLite rows against the dataset a second time.
    input_text: str
    raw_response_text: Optional[str]


def _load_dataset(path: str) -> list[dict[str, Any]]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def build_scored_calls(
    rows: list[dict[str, Any]], ground_truth: dict[str, dict[str, Any]]
) -> list[ScoredCall]:
    calls = []
    for row in rows:
        example = ground_truth.get(row["example_id"])
        if example is None:
            # Row references an example_id no longer in the dataset (e.g.
            # dataset edited after the run) - nothing to grade it against.
            continue

        tags = example.get("tags", [])
        normalized_expected = normalize_extraction(example.get("expected_output", {}))
        is_api_error = row["error"] is not None

        normalized_predicted = None
        field_correct: dict[str, bool] = {}
        is_valid = False
        if not is_api_error:
            parsed, is_valid = validate_extraction(row["raw_response_text"])
            if is_valid:
                normalized_predicted = normalize_extraction(parsed)
                field_correct = {
                    field: normalized_predicted[field] == normalized_expected[field]
                    for field in FIELDS
                }

        calls.append(ScoredCall(
            provider=row["provider"],
            model=row["model"],
            example_id=row["example_id"],
            run_index=row["run_index"],
            tags=tags,
            difficulty=difficulty(tags),
            is_api_error=is_api_error,
            is_valid=is_valid,
            normalized_predicted=normalized_predicted,
            normalized_expected=normalized_expected,
            field_correct=field_correct,
            is_fully_correct=is_valid and all(field_correct.values()),
            cost_usd=row["cost_usd"] or 0.0,
            latency_ms=row["latency_ms"] or 0.0,
            input_text=row["input_text"],
            raw_response_text=row.get("raw_response_text"),
        ))
    return calls


def _full_match_rate(valid_calls: list[ScoredCall]) -> float:
    """valid_calls must already be filtered to is_valid=True."""
    if not valid_calls:
        return 0.0
    return sum(1 for c in valid_calls if c.is_fully_correct) / len(valid_calls)


def aggregate_model_metrics(calls: list[ScoredCall]) -> dict[str, Any]:
    total = len(calls)
    attempted = [c for c in calls if not c.is_api_error]  # got a real response
    valid = [c for c in attempted if c.is_valid]

    per_field_f1 = {}
    per_field_accuracy = {}
    for field in FIELDS:
        pairs = [(c.normalized_expected[field], c.normalized_predicted[field]) for c in valid]
        per_field_f1[field] = multiclass_f1(pairs)["macro_f1"]
        per_field_accuracy[field] = accuracy(pairs)

    all_tags = sorted({tag for c in calls for tag in c.tags})
    per_tag_accuracy = {
        tag: _full_match_rate([c for c in valid if tag in c.tags]) for tag in all_tags
    }

    latencies = [c.latency_ms for c in attempted]
    total_cost = sum(c.cost_usd for c in calls)

    return {
        "num_calls": total,
        "num_api_errors": total - len(attempted),
        "num_attempted": len(attempted),
        "insufficient_data": (
            total > 0 and (len(attempted) / total) < INSUFFICIENT_DATA_THRESHOLD
        ),
        "json_validity_rate": len(valid) / len(attempted) if attempted else 0.0,
        "overall_accuracy": _full_match_rate(valid),
        "easy_accuracy": _full_match_rate([c for c in valid if c.difficulty == "easy"]),
        "hard_accuracy": _full_match_rate([c for c in valid if c.difficulty == "hard"]),
        "per_field_accuracy": per_field_accuracy,
        "per_field_f1": per_field_f1,
        "per_tag_accuracy": per_tag_accuracy,
        "consistency": consistency_report(calls),
        "cost_per_1k_calls": (total_cost / total * 1000) if total else 0.0,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
    }


def score_run(
    db_path: str, dataset_path: str, run_ids: Optional[list[str]] = None
) -> dict[str, dict[str, Any]]:
    """Loads stored calls + dataset ground truth and returns per-model
    aggregated metrics, keyed by the `models:` config entry (e.g. "groq",
    "openrouter_gemma"). run_ids restricts scoring to specific benchmark
    invocations; omit to score every row ever stored in the DB.

    CAUTION for consistency specifically: consistency groups by example_id
    alone, not by (run_id, run_index). Scoring across two invocations that
    each recorded their own run_index 0..N-1 (e.g. a cache-hit re-run of the
    same config) silently double-counts those rows as extra "runs" per
    example, inflating N and skewing agreement/distribution. Pass the
    specific run_id(s) you actually mean to compare when in doubt."""
    rows = fetch_all(db_path)
    if run_ids is not None:
        run_id_set = set(run_ids)
        rows = [r for r in rows if r["run_id"] in run_id_set]

    dataset = _load_dataset(dataset_path)
    ground_truth = {ex["id"]: ex for ex in dataset}

    calls = build_scored_calls(rows, ground_truth)

    by_model: dict[str, list[ScoredCall]] = defaultdict(list)
    for call in calls:
        by_model[call.provider].append(call)

    return {model: aggregate_model_metrics(c) for model, c in sorted(by_model.items())}
