"""
Consistency/reliability across repeated runs of the same (model, example).
Answers two distinct questions the README asks for:
  - agreement: did every run produce the SAME normalized extraction?
  - stability: of N runs, how many were actually correct - distinguishing
    "correct 3/3" from "correct 2/3" instead of collapsing both into one
    accuracy number.

Requires src/runner.py's run_index to be part of the cache key (see
src/cache.py) - otherwise every run_index within one invocation would replay
the same cached answer and "3 runs" would silently be "1 run x 3", making
every model look perfectly, artificially consistent.
"""

import statistics
from collections import defaultdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.scoring.scorer import ScoredCall


def consistency_report(calls: list["ScoredCall"]) -> dict[str, Any]:
    """calls: every ScoredCall for ONE model, spanning however many
    run_index values it has per example. Groups by example_id internally.

    API-error calls (rate limits, exhausted retries, bad model id - see
    ScoredCall.is_api_error) are EXCLUDED before grouping, for the same
    reason they're excluded from accuracy/F1 denominators elsewhere: an
    error means the call never reached the model at all, so it isn't
    evidence the model was inconsistent - it's just a missing sample.
    Without this, a run that partially fails (e.g. hitting a shared
    rate/day cap partway through) would count "1 real answer + 2 error
    placeholders" as maximal disagreement on every single example,
    reporting an infrastructure outage as if it were model instability.
    Invalid-but-attempted JSON (the model responded, just not validly) is
    NOT excluded - that's still a real, comparable outcome ("INVALID" is
    itself a valid signature value), since a model that sometimes garbles
    its JSON and sometimes doesn't IS genuinely inconsistent.
    """
    attempted = [c for c in calls if not c.is_api_error]

    by_example: dict[str, list["ScoredCall"]] = defaultdict(list)
    for call in attempted:
        by_example[call.example_id].append(call)

    agreement_count = 0
    correct_fractions: list[float] = []
    distribution: dict[str, int] = defaultdict(int)

    for runs in by_example.values():
        n = len(runs)
        if n == 0:
            continue

        # "INVALID" is a real, comparable signature value here (distinct
        # from any valid extraction) so a model that's invalid on every run
        # still counts as "agreeing" with itself, and one valid + one
        # invalid run correctly counts as disagreement.
        signatures = {
            tuple(sorted(r.normalized_predicted.items())) if r.is_valid else "INVALID"
            for r in runs
        }
        if len(signatures) == 1:
            agreement_count += 1

        correct = sum(1 for r in runs if r.is_fully_correct)
        correct_fractions.append(correct / n)
        distribution[f"{correct}/{n}"] += 1

    num_examples = len(by_example)
    return {
        "num_examples": num_examples,
        "num_calls_excluded_as_api_errors": len(calls) - len(attempted),
        "agreement_rate": agreement_count / num_examples if num_examples else 0.0,
        "mean_correct_fraction": (
            statistics.mean(correct_fractions) if correct_fractions else 0.0
        ),
        # Population stdev: these examples ARE the whole population we're
        # describing ("how much did accuracy vary across the examples we
        # actually have"), not a sample standing in for a larger one.
        "std_correct_fraction": (
            statistics.pstdev(correct_fractions) if len(correct_fractions) > 1 else 0.0
        ),
        "distribution": dict(sorted(distribution.items())),
    }
