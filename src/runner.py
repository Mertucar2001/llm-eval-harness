"""
Orchestrates a benchmark run: load config -> load dataset -> run every
example through every configured model, n_runs times each -> collect raw
results.

Phase 1 keeps results in memory and only prints a summary; persistence
(src/store.py) and scoring (src/scoring/) are separate concerns added in
later phases so this file doesn't grow a dependency on either.
"""

import json
from pathlib import Path
from typing import Any

import yaml

from src.adapters.base import BaseAdapter
from src.adapters.fake_adapter import FakeAdapter
from src.tasks.parts_extraction import build_prompt

# Model name (as it appears in config.yaml's `models:` list) -> adapter
# class. Adding a real provider in Phase 2 means adding one entry here and
# one new adapter file - src/runner.py's control flow doesn't change.
ADAPTER_REGISTRY: dict[str, type[BaseAdapter]] = {
    "fake": FakeAdapter,
}


def load_config(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset(path: str) -> list[dict[str, Any]]:
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def get_adapter(model_name: str, dry_run: bool) -> BaseAdapter:
    """Resolves a configured model name to an adapter instance.

    --dry-run forces the FakeAdapter regardless of the configured model
    name. This matters once real providers exist: a dry-run of a config
    that lists "gpt-4o" exercises the full pipeline (prompt building,
    parsing, later scoring/storage) with zero API calls and zero cost.
    In Phase 1 "fake" is the only registered model, so this is a no-op.
    """
    if dry_run:
        return FakeAdapter()
    if model_name not in ADAPTER_REGISTRY:
        raise ValueError(
            f"No adapter implemented yet for model '{model_name}'. "
            f"Implemented: {list(ADAPTER_REGISTRY)}. "
            "Real provider adapters land in Phase 2+; use --dry-run to "
            "exercise the pipeline with the fake adapter in the meantime."
        )
    return ADAPTER_REGISTRY[model_name]()


def run_benchmark(config: dict[str, Any], dry_run: bool = False) -> list[dict[str, Any]]:
    dataset = load_dataset(config["dataset_path"])
    model_names = config["models"]
    n_runs = config.get("n_runs", 1)

    adapters = {name: get_adapter(name, dry_run) for name in model_names}

    results = []
    for example in dataset:
        prompt = build_prompt(example["input"])
        for model_name in model_names:
            adapter = adapters[model_name]
            for run_index in range(n_runs):
                output = adapter.generate(prompt, params={})

                try:
                    parsed_output = json.loads(output["text"])
                    parse_error = None
                except json.JSONDecodeError as e:
                    parsed_output = None
                    parse_error = str(e)

                results.append({
                    "example_id": example["id"],
                    "model": model_name,
                    "run_index": run_index,
                    "input": example["input"],
                    "expected_output": example.get("expected_output"),
                    "tags": example.get("tags", []),
                    "raw_text": output["text"],
                    "parsed_output": parsed_output,
                    "parse_error": parse_error,
                    "input_tokens": output["input_tokens"],
                    "output_tokens": output["output_tokens"],
                    "latency_ms": output["latency_ms"],
                })

    return results


def print_summary(results: list[dict[str, Any]], sample_size: int = 3) -> None:
    models = sorted({r["model"] for r in results})
    examples = sorted({r["example_id"] for r in results})
    parse_failures = [r for r in results if r["parse_error"] is not None]

    print(f"Ran {len(results)} results over {len(examples)} example(s) "
          f"x {len(models)} model(s): {', '.join(models)}")
    print(f"JSON parse failures: {len(parse_failures)}")

    print(f"\nSample output(s) (first {sample_size}):")
    for r in results[:sample_size]:
        print(f"  [{r['example_id']}] model={r['model']} "
              f"latency_ms={r['latency_ms']} "
              f"tokens_in/out={r['input_tokens']}/{r['output_tokens']}")
        print(f"    input:    {r['input']}")
        print(f"    parsed:   {r['parsed_output']}")
        print(f"    expected: {r['expected_output']}")
