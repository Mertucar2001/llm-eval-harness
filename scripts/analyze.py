"""
Aggregates stored SQLite call rows into the accuracy/cost/latency/
consistency trade-off table.

    python scripts/analyze.py --config config/config.yaml
    python scripts/analyze.py --config config/config.yaml --run-id <uuid> --run-id <uuid>

Omit --run-id to score every row ever stored in the DB at config.store.db_path.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis import print_analysis  # noqa: E402
from src.runner import load_config  # noqa: E402
from src.scoring import score_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Score stored benchmark results and print the trade-off table."
    )
    parser.add_argument("--config", default="config/config.yaml", help="Path to config YAML.")
    parser.add_argument(
        "--run-id", action="append", dest="run_ids",
        help="Restrict scoring to this run_id (repeatable). Omit to score every stored row.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    db_path = config.get("store", {}).get("db_path", "results/runs.db")
    dataset_path = config["dataset_path"]

    metrics = score_run(db_path, dataset_path, run_ids=args.run_ids)
    print_analysis(metrics)


if __name__ == "__main__":
    main()
