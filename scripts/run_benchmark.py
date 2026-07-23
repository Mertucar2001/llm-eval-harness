"""
CLI entrypoint. Run from the project root:

    python scripts/run_benchmark.py --config config/config.yaml --dry-run

--dry-run forces every configured model to use the offline FakeAdapter, so
this always runs with zero network calls and zero cost - the only mode
Phase 1 supports, and a useful safety net in later phases too.
"""

import argparse
import sys
from pathlib import Path

# Running this file directly (not via `python -m`) puts scripts/ on
# sys.path, not the project root - insert the root explicitly so
# `from src...` imports resolve regardless of how the script is invoked.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.runner import load_config, print_summary, run_benchmark  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the LLM eval harness benchmark.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Use the offline fake adapter for every model - no network calls, no cost.",
    )
    args = parser.parse_args()

    if not args.dry_run:
        parser.error(
            "Phase 1 only supports --dry-run (no real provider adapters exist yet)."
        )

    config = load_config(args.config)
    results = run_benchmark(config, dry_run=args.dry_run)
    print_summary(results)


if __name__ == "__main__":
    main()
