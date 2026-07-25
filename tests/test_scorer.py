"""
Integration-level scorer tests: hand-crafted SQLite-row-shaped dicts joined
against hand-crafted ground truth, exercising the brand-trap case, invalid-
JSON exclusion from field-accuracy denominators, and consistency across
repeated runs. No SQLite file, no network - build_scored_calls/
aggregate_model_metrics take plain dicts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.scorer import aggregate_model_metrics, build_scored_calls


def _row(**overrides):
    row = {
        "provider": "test_model",
        "model": "test-model-id",
        "example_id": "ex1",
        "run_index": 0,
        "raw_response_text": (
            '{"category":"c","brand":"b","part_number":null,'
            '"condition":"new","language":"en"}'
        ),
        "cost_usd": 0.0,
        "latency_ms": 100.0,
        "error": None,
        "input_text": "some listing text",
    }
    row.update(overrides)
    return row


def _dataset(example_id, expected_output, tags=None):
    return {example_id: {"id": example_id, "expected_output": expected_output, "tags": tags or []}}


def test_brand_trap_correct_when_model_says_unknown():
    ground_truth = _dataset("ex1", {
        "category": "turbocharger", "brand": "unknown", "part_number": None,
        "condition": "used", "language": "tr",
    }, tags=["brand_trap"])
    row = _row(raw_response_text=(
        '{"category":"turbocharger","brand":"unknown","part_number":null,'
        '"condition":"used","language":"tr"}'
    ))
    calls = build_scored_calls([row], ground_truth)
    assert calls[0].is_fully_correct is True
    assert calls[0].difficulty == "hard"


def test_brand_trap_wrong_when_model_hallucinates_vehicle_brand():
    ground_truth = _dataset("ex1", {
        "category": "turbocharger", "brand": "unknown", "part_number": None,
        "condition": "used", "language": "tr",
    }, tags=["brand_trap"])
    row = _row(raw_response_text=(
        '{"category":"turbocharger","brand":"BMW","part_number":null,'
        '"condition":"used","language":"tr"}'
    ))
    calls = build_scored_calls([row], ground_truth)
    assert calls[0].field_correct["brand"] is False
    assert calls[0].is_fully_correct is False


def test_mann_filter_hyphen_vs_space_scored_correct():
    """The exact real-world case from the Phase 3 validation run: dataset
    ground truth spells the brand "Mann Filter" (space); the listing text
    (and both Groq and the fake adapter, faithfully copying it) says
    "Mann-Filter" (hyphen). Brand normalization now treats these as
    equivalent, so this must score as a full match, not a brand mismatch."""
    ground_truth = _dataset("ex1", {
        "category": "oil filter", "brand": "Mann Filter", "part_number": "W712/75",
        "condition": "new", "language": "en",
    }, tags=["easy"])
    row = _row(raw_response_text=(
        '{"category":"oil filter","brand":"Mann-Filter","part_number":"W712/75",'
        '"condition":"new","language":"en"}'
    ))
    calls = build_scored_calls([row], ground_truth)
    assert calls[0].field_correct["brand"] is True
    assert calls[0].is_fully_correct is True


def test_part_number_normalized_before_comparison():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": "3000990073",
        "condition": "new", "language": "en",
    })
    row = _row(raw_response_text=(
        '{"category":"c","brand":"b","part_number":"3000 990 073",'
        '"condition":"new","language":"en"}'
    ))
    calls = build_scored_calls([row], ground_truth)
    assert calls[0].field_correct["part_number"] is True


def test_invalid_json_excluded_from_field_accuracy_denominator():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    rows = [
        _row(raw_response_text="not valid json"),
        _row(run_index=1, raw_response_text=(
            '{"category":"c","brand":"b","part_number":null,'
            '"condition":"new","language":"en"}'
        )),
    ]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)

    assert metrics["num_calls"] == 2
    assert metrics["json_validity_rate"] == 0.5
    # overall_accuracy is computed only over the 1 valid call (fully correct),
    # not diluted or zeroed by the invalid one.
    assert metrics["overall_accuracy"] == 1.0


def test_api_error_excluded_from_json_validity_denominator():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    rows = [_row(
        error="openrouter: HTTP 404 calling model 'x': not found",
        raw_response_text=None, cost_usd=0.0, latency_ms=0.0,
    )]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)

    assert metrics["num_calls"] == 1
    assert metrics["num_api_errors"] == 1
    # No attempted (non-error) calls at all - rate is defined as 0.0, not
    # a division error, and the row never gets counted as a false failure.
    assert metrics["json_validity_rate"] == 0.0


def test_consistency_agreement_and_distribution_across_three_runs():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    correct = (
        '{"category":"c","brand":"b","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    wrong = (
        '{"category":"c","brand":"WRONG","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    rows = [
        _row(run_index=0, raw_response_text=correct),
        _row(run_index=1, raw_response_text=correct),
        _row(run_index=2, raw_response_text=wrong),
    ]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)
    consistency = metrics["consistency"]

    # 2 of 3 runs correct on this one example - distinguished from 3/3.
    assert consistency["distribution"] == {"2/3": 1}
    # Not every run produced the identical extraction, so no agreement.
    assert consistency["agreement_rate"] == 0.0


def test_consistency_full_agreement_when_all_runs_match():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    correct = (
        '{"category":"c","brand":"b","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    rows = [_row(run_index=i, raw_response_text=correct) for i in range(3)]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)
    consistency = metrics["consistency"]

    assert consistency["agreement_rate"] == 1.0
    assert consistency["distribution"] == {"3/3": 1}


def test_api_errors_excluded_from_consistency_not_counted_as_disagreement():
    """The exact real-world case from re-running with n_runs=3: run_index 0
    succeeded before a shared rate/day cap was hit, then run_index 1 and 2
    both came back as API errors (not model output at all). This must NOT
    be scored as "the model disagreed with itself on every example" - the
    2 error calls are excluded, leaving 1 real, trivially self-agreeing
    sample, not 3 runs in conflict."""
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    correct = (
        '{"category":"c","brand":"b","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    rows = [
        _row(run_index=0, raw_response_text=correct),
        _row(run_index=1, error="openrouter: HTTP 429: Rate limit exceeded",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
        _row(run_index=2, error="openrouter: HTTP 429: Rate limit exceeded",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
    ]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)
    consistency = metrics["consistency"]

    assert consistency["num_calls_excluded_as_api_errors"] == 2
    # Only 1 real (non-error) sample for this example - it trivially
    # agrees with itself, distribution is "1/1", not "1/3" or "0/3".
    assert consistency["agreement_rate"] == 1.0
    assert consistency["distribution"] == {"1/1": 1}


def test_consistency_no_data_when_every_run_is_an_api_error():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    rows = [
        _row(run_index=i, error="openrouter: HTTP 429: Rate limit exceeded",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0)
        for i in range(3)
    ]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)
    consistency = metrics["consistency"]

    assert consistency["num_examples"] == 0
    assert consistency["num_calls_excluded_as_api_errors"] == 3
    assert consistency["agreement_rate"] == 0.0


def test_insufficient_data_flagged_when_majority_of_calls_error():
    """The real gemma case: most calls fail at the backend, but a handful
    succeed - enough that num_examples > 0 and agreement_rate would print a
    normal-looking (and misleadingly high, from near-single-sample examples)
    percentage if not flagged separately from the true NO-DATA case above."""
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    correct = (
        '{"category":"c","brand":"b","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    rows = [
        _row(run_index=0, raw_response_text=correct),
        _row(run_index=1, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
        _row(run_index=2, error="openrouter: HTTP 429: Provider returned error",
             raw_response_text=None, cost_usd=0.0, latency_ms=0.0),
    ]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)

    assert metrics["num_attempted"] == 1
    assert metrics["insufficient_data"] is True


def test_sufficient_data_not_flagged_when_most_calls_succeed():
    ground_truth = _dataset("ex1", {
        "category": "c", "brand": "b", "part_number": None,
        "condition": "new", "language": "en",
    })
    correct = (
        '{"category":"c","brand":"b","part_number":null,'
        '"condition":"new","language":"en"}'
    )
    rows = [_row(run_index=i, raw_response_text=correct) for i in range(3)]
    calls = build_scored_calls(rows, ground_truth)
    metrics = aggregate_model_metrics(calls)

    assert metrics["insufficient_data"] is False
