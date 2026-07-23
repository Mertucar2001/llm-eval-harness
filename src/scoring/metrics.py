"""
Generic multiclass precision/recall/F1 over (true, predicted) value pairs.
Used for every field's F1, not just the fixed-vocab ones - condition and
language have a fixed 3-class vocab, but brand and category are open
(the class set is whatever ground-truth values actually appear in the
dataset), and part_number is close to unique-per-example. One generic
implementation covers all five uniformly rather than special-casing the
fixed-vocab fields, which is what lets `unknown` (for condition AND for
brand) be scored as a real class instead of a fallback bucket: a model
that hallucinates a brand when the answer is "unknown" shows up as a false
positive on the "unknown" class and a false negative on whatever it guessed,
exactly like any other wrong answer.
"""

from typing import Any, Optional


def multiclass_f1(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    """pairs: list of (true, predicted) values, already normalized/comparable
    (e.g. via src.scoring.rules.normalize_field). Class set is the union of
    every true and predicted value seen, so a class that was never a correct
    answer but WAS hallucinated still shows up (as pure false positives) -
    nothing is silently dropped.

    Returns {"per_class": {class: {precision, recall, f1, support}},
    "macro_f1": float}. macro_f1 averages F1 equally across classes
    (regardless of how common each class is), which is the right choice
    here since we explicitly want rare-but-important classes like
    "unknown" to weigh as much as "new" rather than get diluted by class
    imbalance.
    """
    classes: set[Optional[str]] = {t for t, _ in pairs} | {p for _, p in pairs}

    per_class: dict[Any, dict[str, float]] = {}
    for cls in classes:
        tp = sum(1 for t, p in pairs if t == cls and p == cls)
        fp = sum(1 for t, p in pairs if t != cls and p == cls)
        fn = sum(1 for t, p in pairs if t == cls and p != cls)

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": tp + fn,
        }

    macro_f1 = (
        sum(v["f1"] for v in per_class.values()) / len(per_class) if per_class else 0.0
    )
    return {"per_class": per_class, "macro_f1": macro_f1}


def accuracy(pairs: list[tuple[Any, Any]]) -> float:
    if not pairs:
        return 0.0
    return sum(1 for t, p in pairs if t == p) / len(pairs)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile - no numpy dependency for one number.
    pct in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[rank]
