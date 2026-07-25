"""
Orchestrates a benchmark run: load config -> load dataset -> run every
configured model through every example, n_runs times each -> cache, cost,
and persist each call as it happens.

Phase 2 added real adapters, SQLite persistence, response caching, real
cost/latency, rate limiting, and a budget cap on top of Phase 1's in-memory
fake-only loop. Phase 3 adds a second OpenRouter-backed model (rate limiters
are now keyed by adapter TYPE, not model_name, so models sharing a real API
host correctly share its rate budget) and raises n_runs to 3 for consistency
measurement (run_index is now part of the cache key - see src/cache.py -
so repeat runs are independent samples, not the same cached answer 3 times).
Everything still flows through one nested loop so the shape stays easy to
follow: per model -> per example -> per run_index -> one call. Model-outer
(not example-outer) is deliberate - see the loop in run_benchmark().

Concurrency note: this runs strictly sequentially. `concurrency.max_concurrent`
in config.yaml is a reserved knob, not yet wired to real parallelism -
running Groq/OpenRouter calls concurrently would need a lock around the
per-provider rate limiter and careful handling of concurrent SQLite writes,
for a benchmark this small (tens of calls, free tiers already capped at
~20/min) that complexity isn't worth it yet. Correctness over speed.
"""

import hashlib
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from src.adapters.base import BaseAdapter
from src.adapters.fake_adapter import FakeAdapter
from src.adapters.groq_adapter import GroqAdapter
from src.adapters.openai_compatible import AdapterError
from src.adapters.openrouter_adapter import OpenRouterAdapter
from src.cache import ResponseCache, make_cache_key
from src.cost import compute_cost, load_pricing
from src.store import init_db, insert_call
from src.tasks.parts_extraction import PROMPT_TEMPLATE, build_prompt

PRICING_PATH = "config/pricing.yaml"


def _build_fake_adapter(provider_cfg: dict, retry_cfg: dict) -> BaseAdapter:
    return FakeAdapter()


def _build_groq_adapter(provider_cfg: dict, retry_cfg: dict) -> BaseAdapter:
    return GroqAdapter(
        base_url=provider_cfg["base_url"],
        api_key_env=provider_cfg["api_key_env"],
        model=provider_cfg["model"],
        max_attempts=retry_cfg.get("max_attempts", 4),
        base_delay_s=retry_cfg.get("base_delay_s", 1.0),
    )


def _build_openrouter_adapter(provider_cfg: dict, retry_cfg: dict) -> BaseAdapter:
    return OpenRouterAdapter(
        base_url=provider_cfg["base_url"],
        api_key_env=provider_cfg["api_key_env"],
        model=provider_cfg["model"],
        max_attempts=retry_cfg.get("max_attempts", 4),
        base_delay_s=retry_cfg.get("base_delay_s", 1.0),
    )


# Adapter type (config.yaml's `providers.<name>.adapter` field - NOT the
# same as the model_name key, since Phase 3 puts two different models on
# the same "openrouter" adapter type) -> factory building the real adapter.
# Adding a fourth real provider means one new adapter file plus one entry
# here - src/runner.py's control flow doesn't change.
ADAPTER_FACTORIES: dict[str, Callable[[dict, dict], BaseAdapter]] = {
    "fake": _build_fake_adapter,
    "groq": _build_groq_adapter,
    "openrouter": _build_openrouter_adapter,
}


class RateLimiter:
    """Blocks just long enough to keep calls under a requests-per-minute
    ceiling. Deliberately dumb (single last-call timestamp) since the
    runner is sequential - see module docstring."""

    def __init__(self, requests_per_minute: float = 0):
        self.min_interval_s = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._last_call: Optional[float] = None

    def wait(self) -> None:
        if self.min_interval_s <= 0 or self._last_call is None:
            self._last_call = time.monotonic()
            return
        elapsed = time.monotonic() - self._last_call
        remaining = self.min_interval_s - elapsed
        if remaining > 0:
            time.sleep(remaining)
        self._last_call = time.monotonic()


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


def get_adapter_type(model_name: str, config: dict[str, Any]) -> str:
    provider_cfg = config.get("providers", {}).get(model_name)
    if provider_cfg is None:
        raise ValueError(
            f"No provider config for model '{model_name}' in config.yaml's "
            f"providers: section."
        )
    adapter_type = provider_cfg.get("adapter")
    if adapter_type not in ADAPTER_FACTORIES:
        raise ValueError(
            f"Unknown adapter type '{adapter_type}' for model '{model_name}'. "
            f"Implemented: {list(ADAPTER_FACTORIES)}."
        )
    return adapter_type


def get_adapter(model_name: str, config: dict[str, Any], dry_run: bool) -> BaseAdapter:
    """Resolves a configured model name to an adapter instance.

    --dry-run forces the FakeAdapter regardless of the configured model
    name, so a config listing real providers can still be smoke-tested with
    zero network calls and zero cost.
    """
    if dry_run:
        return FakeAdapter()
    adapter_type = get_adapter_type(model_name, config)
    provider_cfg = config["providers"][model_name]
    retry_cfg = config.get("retries", {})
    return ADAPTER_FACTORIES[adapter_type](provider_cfg, retry_cfg)


def _rate_limiter_for_adapter_type(adapter_type: str, config: dict[str, Any]) -> RateLimiter:
    rate_limits = config.get("rate_limits", {}) or {}
    rpm = rate_limits.get(f"{adapter_type}_requests_per_minute", 0)
    return RateLimiter(rpm)


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _estimate_input_tokens(dataset: list[dict[str, Any]]) -> int:
    """Cheap word-count proxy for prompt size, used only for the pre-run
    cost estimate (not for real calls, which use provider-reported usage)."""
    if not dataset:
        return 0
    total_words = sum(len(build_prompt(ex["input"]).split()) for ex in dataset)
    return round(total_words / len(dataset))


def estimate_run(config: dict[str, Any]) -> dict[str, Any]:
    """Pre-flight estimate shown to the user before a non-dry-run invocation.
    Token counts are unknown until a real call happens, so this uses a word-
    count proxy for input and the configured max_tokens (a conservative,
    worst-case bound) for output - good enough to catch a misconfigured
    budget before spending anything, exact for the free models this phase
    only ever uses."""
    dataset = load_dataset(config["dataset_path"])
    model_names = config["models"]
    n_runs = config.get("n_runs", 1)
    gen_params = config.get("generation", {})
    pricing = load_pricing(PRICING_PATH)

    avg_input_tokens = _estimate_input_tokens(dataset)
    max_tokens = gen_params.get("max_tokens", 512)
    calls_per_model = len(dataset) * n_runs

    per_model_cost: dict[str, float] = {}
    per_adapter_type_calls: dict[str, int] = {}
    for model_name in model_names:
        provider_cfg = config.get("providers", {}).get(model_name, {})
        model_id = provider_cfg.get("model", model_name)
        cost_per_call = compute_cost(pricing, model_id, avg_input_tokens, max_tokens)
        per_model_cost[model_name] = cost_per_call * calls_per_model

        adapter_type = provider_cfg.get("adapter", model_name)
        per_adapter_type_calls[adapter_type] = (
            per_adapter_type_calls.get(adapter_type, 0) + calls_per_model
        )

    return {
        "num_calls": len(dataset) * len(model_names) * n_runs,
        "num_examples": len(dataset),
        "num_models": len(model_names),
        "n_runs": n_runs,
        "per_model_cost_usd": per_model_cost,
        # Two model_names can share one adapter type (e.g. two OpenRouter
        # models) and therefore one real rate/day budget - broken out
        # separately so a shared free-tier daily cap is easy to eyeball.
        "per_adapter_type_calls": per_adapter_type_calls,
        "estimated_cost_usd": sum(per_model_cost.values()),
    }


def run_benchmark(
    config: dict[str, Any], dry_run: bool = False, use_cache: bool = True
) -> dict[str, Any]:
    dataset = load_dataset(config["dataset_path"])
    model_names = config["models"]
    n_runs = config.get("n_runs", 1)
    gen_params = config.get("generation", {"temperature": 0.0, "max_tokens": 512})
    providers_cfg = config.get("providers", {})

    store_cfg = config.get("store", {"db_path": "results/runs.db"})
    db_path = store_cfg["db_path"]
    init_db(db_path)

    # Two physically separate cache directories - not one shared cache with
    # an extra key field - so a fake response can never land in a file a
    # real response could also read from.
    #
    # Incident this guards against: --dry-run forces every configured model
    # through FakeAdapter, but make_cache_key still hashes the REAL model_id
    # (dry-run doesn't change what model_id a config resolves to), so a
    # dry-run's fake output for model_name="groq" computes the exact same
    # cache key a real groq call would use. Without separation, dry-running
    # once silently overwrites real cached data with fake data, and the next
    # real invocation gets a false cache hit replaying the fake answer
    # instead of calling the API - this happened once during Phase 4
    # development (75 real gemma cache entries got clobbered by a stray
    # --dry-run invocation and had to be hand-recovered from the raw JSON's
    # "adapter" field). Directory separation was chosen over adding an
    # adapter-kind field to make_cache_key's payload because changing the
    # hashed payload would change every existing cache file's key, silently
    # orphaning the entire real cache on upgrade and forcing a full re-fetch
    # against rate-limited free-tier APIs - not worth it when a separate
    # directory gives the same collision-proof guarantee for free.
    cache_cfg = config.get("cache", {"dir": ".cache", "enabled": True})
    _cache_enabled = use_cache and cache_cfg.get("enabled", True)
    real_cache = ResponseCache(cache_cfg["dir"]) if _cache_enabled else None
    fake_cache = ResponseCache(str(Path(cache_cfg["dir"]) / "fake")) if _cache_enabled else None

    pricing = load_pricing(PRICING_PATH)
    budget_cfg = config.get("budget", {}) or {}
    max_budget = budget_cfg.get("max_usd")

    adapters = {name: get_adapter(name, config, dry_run) for name in model_names}

    # Rate limiters are shared per adapter TYPE, not per model_name: two
    # model_names on the same "openrouter" adapter type (Phase 3) hit the
    # same real API host and must split one rate budget, not get one each.
    adapter_types = {} if dry_run else {
        name: get_adapter_type(name, config) for name in model_names
    }
    rate_limiters = {
        adapter_type: _rate_limiter_for_adapter_type(adapter_type, config)
        for adapter_type in set(adapter_types.values())
    }

    run_id = str(uuid.uuid4())
    dataset_hash = _hash_text(Path(config["dataset_path"]).read_text(encoding="utf-8"))
    prompt_template_hash = _hash_text(PROMPT_TEMPLATE)

    results: list[dict[str, Any]] = []
    total_cost = 0.0
    halted_reason: Optional[str] = None

    # Model-outer, example-inner (not the reverse): every example runs to
    # completion for one model before the next model starts. This matters
    # when `models:` is ordered reliable-first, flaky-last (e.g. two
    # OpenRouter models sharing one rate/day budget) - if the shared budget
    # runs out partway through, it's the LAST model in the list that gets
    # cut off, not every model equally at whatever example was in progress.
    for model_name in model_names:
        if halted_reason:
            break
        adapter = adapters[model_name]
        provider_cfg = providers_cfg.get(model_name, {})
        model_id = provider_cfg.get("model", model_name)
        temperature = gen_params.get("temperature", 0.0)
        max_tokens = gen_params.get("max_tokens", 512)
        # True whenever FakeAdapter is what actually ran, regardless of
        # whether that's because --dry-run forced it or because this
        # model_name's own config just is the "fake" adapter type. Drives
        # both which physical cache this model's calls read/write (below)
        # and cost accounting (below): a real model_id's price entry in
        # pricing.yaml must never be charged against tokens FakeAdapter
        # invented - see is_fake_adapter's use at the cost calculation.
        is_fake_adapter = isinstance(adapter, FakeAdapter)
        cache = fake_cache if is_fake_adapter else real_cache

        for example in dataset:
            if halted_reason:
                break
            prompt = build_prompt(example["input"])

            for run_index in range(n_runs):
                if max_budget is not None and total_cost >= max_budget:
                    halted_reason = (
                        f"budget cap of ${max_budget:.4f} reached "
                        f"(spent ${total_cost:.4f})"
                    )
                    break

                cache_key = None
                cached = None
                if cache is not None:
                    cache_key = make_cache_key(
                        model_name, model_id, temperature, max_tokens,
                        prompt, example["input"], run_index,
                    )
                    cached = cache.get(cache_key)

                error: Optional[str] = None
                if cached is not None:
                    output = cached
                    cache_hit = True
                else:
                    cache_hit = False
                    # dry-run always calls the offline FakeAdapter regardless
                    # of model_name (see get_adapter) - no network is hit, so
                    # a real provider's rate limit doesn't apply here.
                    if not dry_run:
                        rate_limiters[adapter_types[model_name]].wait()
                    try:
                        output = adapter.generate(prompt, gen_params)
                    except AdapterError as e:
                        error = str(e)
                        output = {
                            "text": None, "input_tokens": 0, "output_tokens": 0,
                            "latency_ms": 0.0, "raw": None,
                        }
                    if error is None and cache is not None:
                        cache.set(cache_key, output)

                # is_fake_adapter check matters once a model_name's real
                # model_id has a nonzero pricing.yaml entry (Phase 5): a
                # --dry-run call still resolves model_id to e.g.
                # "anthropic/claude-opus-4.8" for cost.py's lookup, so
                # without this guard a dry run would compute a fictitious
                # nonzero cost from FakeAdapter's token counts against a
                # real per-token price - silently breaking --dry-run's
                # documented "zero cost" guarantee and, worse, able to trip
                # the budget cap on a run that never called a real API.
                cost = (
                    0.0 if (error or is_fake_adapter)
                    else compute_cost(
                        pricing, model_id,
                        output.get("input_tokens", 0), output.get("output_tokens", 0),
                    )
                )
                total_cost += cost

                parsed_output = None
                parse_error = None
                if error is None:
                    try:
                        parsed_output = json.loads(output["text"])
                    except (json.JSONDecodeError, TypeError) as e:
                        parse_error = str(e)

                raw = output.get("raw")
                model_version = raw.get("model") if isinstance(raw, dict) else None

                row = {
                    "run_id": run_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "provider": model_name,
                    "model": model_id,
                    "model_version": model_version,
                    "temperature": temperature,
                    "example_id": example["id"],
                    "run_index": run_index,
                    "input_text": example["input"],
                    "prompt_template_hash": prompt_template_hash,
                    "dataset_hash": dataset_hash,
                    "raw_response_text": output.get("text"),
                    "input_tokens": output.get("input_tokens", 0),
                    "output_tokens": output.get("output_tokens", 0),
                    "cost_usd": cost,
                    "latency_ms": output.get("latency_ms", 0.0),
                    "cache_hit": cache_hit,
                    "error": error,
                }
                insert_call(db_path, row)

                results.append({
                    **row,
                    "model_name": model_name,
                    "expected_output": example.get("expected_output"),
                    "tags": example.get("tags", []),
                    "parsed_output": parsed_output,
                    "parse_error": parse_error,
                })

    return {
        "run_id": run_id,
        "results": results,
        "total_cost_usd": total_cost,
        "halted_reason": halted_reason,
    }


def print_summary(summary: dict[str, Any], sample_size: int = 3) -> None:
    results = summary["results"]
    models = sorted({r["provider"] for r in results})
    examples = sorted({r["example_id"] for r in results})
    parse_failures = [r for r in results if r["parse_error"] is not None]
    errors = [r for r in results if r["error"] is not None]
    cache_hits = [r for r in results if r["cache_hit"]]

    print(f"Ran {len(results)} call(s) over {len(examples)} example(s) "
          f"x {len(models)} model(s): {', '.join(models)}")
    print(f"Run id: {summary['run_id']}")
    print(f"Cache hits: {len(cache_hits)}/{len(results)}")
    print(f"Errors: {len(errors)}")
    print(f"JSON parse failures: {len(parse_failures)}")
    print(f"Total cost: ${summary['total_cost_usd']:.6f}")
    if summary.get("halted_reason"):
        print(f"HALTED EARLY: {summary['halted_reason']}")

    print(f"\nSample result(s) (first {sample_size}):")
    for r in results[:sample_size]:
        print(f"  [{r['example_id']}] model={r['provider']} "
              f"latency_ms={r['latency_ms']} "
              f"tokens_in/out={r['input_tokens']}/{r['output_tokens']} "
              f"cost_usd={r['cost_usd']:.6f} cache_hit={r['cache_hit']}")
        if r["error"]:
            print(f"    ERROR: {r['error']}")
        else:
            print(f"    input:    {r['input_text']}")
            print(f"    parsed:   {r['parsed_output']}")
            print(f"    expected: {r['expected_output']}")
