"""
Scorer implementing the locked ground-truth rules from the project README:
part_number normalization, case-insensitive brand/category matching,
brand-trap handling (vehicle brand present -> brand="unknown" is a correct
answer, not a fallback), JSON/schema validity tracked as its own metric,
per-field accuracy AND multiclass F1 (unknown/new/used and tr/de/en as real
classes, not a bucket), easy/hard and per-tag breakdowns, and consistency
across repeated runs (agreement + correct-K-of-N stability).

Public entrypoint: score_run(db_path, dataset_path, run_ids=None).
"""

from src.scoring.rules import FIELDS, HARD_TAGS, difficulty, normalize_extraction
from src.scoring.scorer import ScoredCall, aggregate_model_metrics, build_scored_calls, score_run
from src.scoring.validation import validate_extraction

__all__ = [
    "FIELDS",
    "HARD_TAGS",
    "ScoredCall",
    "aggregate_model_metrics",
    "build_scored_calls",
    "difficulty",
    "normalize_extraction",
    "score_run",
    "validate_extraction",
]
