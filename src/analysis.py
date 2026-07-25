"""
Aggregates scored, stored results (src/scoring/) into the headline
trade-off table: one row per model across accuracy, cost, latency, and
consistency - answering "which model would you actually pick" rather than
just "which model is smartest". Easy-vs-hard and per-tag breakdowns are kept
as separate tables (not blended into the trade-off table's columns) since
they answer a different question: not "how good is this model" but "WHERE
does it fail".
"""

from typing import Any

from src.scoring import FIELDS


def build_tradeoff_rows(metrics_by_model: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for model, m in metrics_by_model.items():
        row = {
            "model": model,
            "num_calls": m["num_calls"],
            "num_attempted": m["num_attempted"],
            "insufficient_data": m["insufficient_data"],
            "json_validity_rate": m["json_validity_rate"],
            "overall_accuracy": m["overall_accuracy"],
            "easy_accuracy": m["easy_accuracy"],
            "hard_accuracy": m["hard_accuracy"],
            "consistency_agreement": m["consistency"]["agreement_rate"],
            "cost_per_1k_calls": m["cost_per_1k_calls"],
            "latency_p50_ms": m["latency_p50_ms"],
            "latency_p95_ms": m["latency_p95_ms"],
        }
        for field in FIELDS:
            row[f"f1_{field}"] = m["per_field_f1"][field]
        rows.append(row)
    return rows


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _markdown_table(headers: list[str], body_rows: list[list[str]]) -> str:
    lines = [" | ".join(headers), " | ".join("---" for _ in headers)]
    lines += [" | ".join(row) for row in body_rows]
    return "\n".join(lines)


def format_tradeoff_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "model", "n", "json_valid", "overall_acc", "easy_acc", "hard_acc",
        "f1_cat", "f1_brand", "f1_partno", "f1_cond", "f1_lang",
        "consistency", "cost/1k_calls", "p50_ms", "p95_ms",
    ]
    body = []
    footnotes = []
    for r in rows:
        if r["insufficient_data"]:
            # n, cost, and latency are still real (computed only over the
            # calls that actually succeeded) and left as-is; every graded
            # column is replaced with a marker rather than a number that
            # would sit next to fully-sampled models looking equally solid.
            footnotes.append(
                f"* {r['model']}: insufficient data - only "
                f"{r['num_attempted']}/{r['num_calls']} call(s) got a real "
                f"response (rest failed at the API/backend level). Accuracy "
                f"and consistency are not reported - too sparse to be "
                f"comparable to a fully-sampled model."
            )
            body.append([
                r["model"], str(r["num_calls"]),
                "N/A*", "N/A*", "N/A*", "N/A*",
                "N/A*", "N/A*", "N/A*", "N/A*", "N/A*", "N/A*",
                f"${r['cost_per_1k_calls']:.4f}",
                f"{r['latency_p50_ms']:.0f}", f"{r['latency_p95_ms']:.0f}",
            ])
            continue
        body.append([
            r["model"], str(r["num_calls"]),
            _fmt_pct(r["json_validity_rate"]), _fmt_pct(r["overall_accuracy"]),
            _fmt_pct(r["easy_accuracy"]), _fmt_pct(r["hard_accuracy"]),
            f"{r['f1_category']:.2f}", f"{r['f1_brand']:.2f}",
            f"{r['f1_part_number']:.2f}", f"{r['f1_condition']:.2f}",
            f"{r['f1_language']:.2f}", _fmt_pct(r["consistency_agreement"]),
            f"${r['cost_per_1k_calls']:.4f}",
            f"{r['latency_p50_ms']:.0f}", f"{r['latency_p95_ms']:.0f}",
        ])
    table = _markdown_table(headers, body)
    if footnotes:
        table += "\n\n" + "\n".join(footnotes)
    return table


def format_per_field_accuracy_table(metrics_by_model: dict[str, dict[str, Any]]) -> str:
    headers = ["model"] + FIELDS
    body = [
        (
            [model] + ["N/A*"] * len(FIELDS) if m["insufficient_data"]
            else [model] + [_fmt_pct(m["per_field_accuracy"][field]) for field in FIELDS]
        )
        for model, m in metrics_by_model.items()
    ]
    return _markdown_table(headers, body)


def format_per_tag_table(metrics_by_model: dict[str, dict[str, Any]]) -> str:
    all_tags = sorted({tag for m in metrics_by_model.values() for tag in m["per_tag_accuracy"]})
    headers = ["model"] + all_tags
    body = [
        (
            [model] + ["N/A*"] * len(all_tags) if m["insufficient_data"]
            else [model] + [_fmt_pct(m["per_tag_accuracy"].get(tag, 0.0)) for tag in all_tags]
        )
        for model, m in metrics_by_model.items()
    ]
    return _markdown_table(headers, body)


def format_consistency_detail(metrics_by_model: dict[str, dict[str, Any]]) -> str:
    lines = []
    for model, m in metrics_by_model.items():
        c = m["consistency"]
        if c["num_examples"] == 0:
            # Genuinely nothing to measure - every call errored. Kept as its
            # own message (distinct from the insufficient_data case below)
            # since "zero real samples" and "some, but too few" are
            # different stories worth telling differently.
            lines.append(
                f"{model}: NO DATA - every call was an API error "
                f"({c['num_calls_excluded_as_api_errors']} excluded), nothing to measure."
            )
            continue
        if m["insufficient_data"]:
            # This model DID produce some real samples (so a naive
            # agreement_rate would print a normal-looking percentage), just
            # not enough of them - e.g. 24/99 calls succeeding is not "0
            # data", but averaging mostly single-sample examples into "100%
            # agreement" would misrepresent it as more reliable than a
            # fully-sampled model.
            lines.append(
                f"{model}: INSUFFICIENT DATA - only {m['num_attempted']}/"
                f"{m['num_calls']} call(s) succeeded (backend errors on the "
                f"rest). Too sparse for a reliable accuracy/consistency read "
                f"- not comparable to a fully-sampled model."
            )
            continue
        excluded_note = (
            f" [{c['num_calls_excluded_as_api_errors']} call(s) excluded as API "
            f"errors - not counted as disagreement]"
            if c["num_calls_excluded_as_api_errors"] else ""
        )
        lines.append(
            f"{model}: agreement={_fmt_pct(c['agreement_rate'])} over "
            f"{c['num_examples']} example(s); mean correct-fraction="
            f"{c['mean_correct_fraction']:.2f} (std={c['std_correct_fraction']:.3f}); "
            f"distribution={c['distribution']}{excluded_note}"
        )
    return "\n".join(lines)


def print_analysis(metrics_by_model: dict[str, dict[str, Any]]) -> None:
    if not metrics_by_model:
        print("No scored rows found.")
        return
    print("=== Trade-off table ===")
    print(format_tradeoff_table(build_tradeoff_rows(metrics_by_model)))
    print("\n=== Per-field accuracy ===")
    print(format_per_field_accuracy_table(metrics_by_model))
    print("\n=== Per-tag accuracy ===")
    print(format_per_tag_table(metrics_by_model))
    print("\n=== Consistency detail ===")
    print(format_consistency_detail(metrics_by_model))
