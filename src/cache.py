"""
Disk-based response cache so re-running the same (provider, model, params,
prompt, input, run_index) never re-spends or re-hits the network. One JSON
file per cache key under the configured cache dir - simple enough to
inspect or delete by hand, and no separate DB engine to reason about.

run_index is part of the key deliberately: Phase 3 needs N independently
re-sampled runs per example to measure consistency (agreement across runs,
correct-K-of-N). Without run_index in the key, every run_index would hash
to the same key and runs 2..N would just replay run 0's cached answer,
silently collapsing "3 independent samples" into "1 sample repeated 3
times" - defeating the entire measurement without erroring.

This module doesn't know or care which adapter produced a given response -
the key is (provider, model, params, prompt, input, run_index) regardless
of whether a real API or FakeAdapter answered. That means a ResponseCache
pointed at the same directory for both real and --dry-run/fake traffic can
collide: FakeAdapter's output for model_name="groq" hashes to the exact
same key a real groq call would use, since dry-run doesn't change what
model_id a config resolves to. src/runner.py is what prevents this in
practice, by pointing fake-adapter traffic at a physically separate
ResponseCache instance (a "fake" subdirectory) - never by changing what
this module hashes. See run_benchmark()'s real_cache/fake_cache split.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


def make_cache_key(
    provider: str,
    model: str,
    temperature: float,
    max_tokens: int,
    prompt: str,
    input_text: str,
    run_index: int = 0,
) -> str:
    payload = json.dumps(
        {
            "provider": provider,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "prompt": prompt,
            "input_text": input_text,
            "run_index": run_index,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        path = self._path(key)
        if not path.exists():
            return None
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def set(self, key: str, value: dict[str, Any]) -> None:
        with open(self._path(key), "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
