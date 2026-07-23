import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.metrics import accuracy, multiclass_f1, percentile


def test_multiclass_f1_perfect_predictions():
    pairs = [("new", "new"), ("used", "used"), ("unknown", "unknown")]
    result = multiclass_f1(pairs)
    assert result["macro_f1"] == 1.0


def test_unknown_is_scored_as_a_real_class_not_ignored():
    pairs = [("unknown", "unknown"), ("unknown", "unknown"), ("new", "new")]
    result = multiclass_f1(pairs)
    assert "unknown" in result["per_class"]
    assert result["per_class"]["unknown"]["f1"] == 1.0
    assert result["per_class"]["unknown"]["support"] == 2


def test_all_new_guess_model_is_penalized_on_condition_f1():
    """A model that just guesses 'new' for every example must NOT score
    well on condition - this is the exact failure mode README rule #4
    calls out."""
    ground_truth = ["new", "used", "unknown", "new", "used", "unknown"]
    always_new = ["new"] * 6
    pairs = list(zip(ground_truth, always_new))

    result = multiclass_f1(pairs)

    # "new": perfect recall (every true "new" was predicted), but precision
    # is dragged down by all the false-positive "new" guesses.
    assert result["per_class"]["new"]["recall"] == 1.0
    assert result["per_class"]["new"]["precision"] < 1.0
    # "used"/"unknown" are never predicted -> zero recall, zero F1.
    assert result["per_class"]["used"]["f1"] == 0.0
    assert result["per_class"]["unknown"]["f1"] == 0.0
    # Macro F1 (equal weight per class) must be well below what a model
    # actually distinguishing all three classes would score.
    assert result["macro_f1"] < 0.5


def test_hallucinated_class_shows_up_as_false_positive():
    # Model predicts a brand that never appears in ground truth at all.
    pairs = [("bosch", "bosch"), ("unknown", "ngk")]
    result = multiclass_f1(pairs)
    assert "ngk" in result["per_class"]
    assert result["per_class"]["ngk"]["precision"] == 0.0
    assert result["per_class"]["unknown"]["recall"] == 0.0


def test_accuracy_simple_ratio():
    assert accuracy([("a", "a"), ("a", "b")]) == 0.5
    assert accuracy([]) == 0.0


def test_percentile_p50_and_p95():
    values = list(range(1, 101))  # 1..100
    assert 49 <= percentile(values, 50) <= 51
    assert percentile(values, 95) >= 94
    assert percentile([], 50) == 0.0
