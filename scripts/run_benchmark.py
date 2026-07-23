"""
CLI entrypoint. Run from the project root:

    python scripts/run_benchmark.py --config config/config.yaml --dry-run
    python scripts/run_benchmark.py --config config/config.yaml
    python scripts/run_benchmark.py --config config/config.yaml --no-cache --yes

--dry-run forces every configured model to use the offline FakeAdapter - zero
network calls, zero cost, no confirmation prompt.

Without --dry-run, real adapters run. Before spending anything, a cost
preview is printed and you're asked to confirm (skip with --yes). All free
models in this phase estimate to $0, but the preview/confirm mechanism stays
in place for when a paid model gets added.
"""

import argparse
import sys
from pathlib import Path

# Running this file directly (not via `python -m`) puts scripts/ on
# sys.path, not the project root - insert the root explicitly so
# `from src...` imports resolve regardless of how the script is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

from src.adapters.openai_compatible import AdapterError  # noqa: E402
from src.runner import (  # noqa: E402
    estimate_run, load_config, print_summary, run_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LLM eval harness benchmark.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Use the offline fake adapter for every model - no network calls, no cost.",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Bypass the response cache: always hit the network, still write a fresh cache entry.",
    )
    parser.add_argument(
        "--yes", action="store_true",
        help="Skip the pre-run cost confirmation prompt.",
    )
    args = parser.parse_args()

    load_dotenv()

    config = load_config(args.config)

    if not args.dry_run:
        estimate = estimate_run(config)
        print(f"Planned: {estimate['num_calls']} call(s) "
              f"({estimate['num_examples']} example(s) x {estimate['num_models']} "
              f"model(s) x {estimate['n_runs']} run(s))")
        for model_name, cost in estimate["per_model_cost_usd"].items():
            print(f"  {model_name}: ${cost:.4f} estimated")
        print(f"Estimated total cost: ${estimate['estimated_cost_usd']:.4f}")

        print("Calls per adapter type (models sharing one adapter share one "
              "real rate/day budget):")
        for adapter_type, calls in estimate["per_adapter_type_calls"].items():
            print(f"  {adapter_type}: {calls} call(s)")

        if not args.yes:
            answer = input("Proceed? [y/N]: ").strip().lower()
            if answer not in ("y", "yes"):
                print("Aborted.")
                sys.exit(0)

    try:
        summary = run_benchmark(config, dry_run=args.dry_run, use_cache=not args.no_cache)
    except AdapterError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print_summary(summary)


if __name__ == "__main__":
    main()
