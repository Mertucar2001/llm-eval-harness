"""
Shared interface for every model adapter (fake, and later OpenAI/Anthropic/etc.).

Design decision: the runner and every downstream phase (scoring, storage,
analysis) only ever talk to this interface, never to a provider SDK
directly. That's what lets Phase 2+ add real providers without touching
src/runner.py - only a new adapter file plus a registry entry.
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseAdapter(ABC):
    """
    Contract for generate(prompt, params) -> dict.

    Args:
        prompt: the fully-rendered prompt string to send to the model.
        params: adapter/model-specific generation parameters
            (e.g. temperature, max_tokens). Adapters ignore keys they
            don't understand rather than raising, so one params dict in
            config.yaml can be shared across dissimilar providers.

    Returns a dict with exactly these keys, regardless of provider, so
    the runner/scorer never need to branch on adapter type:
        text:          str   - raw model output (expected to be JSON text
                                for this task; parsing/validation happens
                                in the scorer, not here)
        input_tokens:  int   - prompt tokens consumed (best-effort; 0 if a
                                provider doesn't report it)
        output_tokens: int   - completion tokens produced
        latency_ms:    float - wall-clock time for the call, in milliseconds
        raw:           Any   - the untouched provider response, kept for
                                debugging/audit; never parsed by callers
    """

    #: Short identifier used in config.yaml's `models:` list and in results.
    #: Subclasses must override this.
    name: str = "base"

    @abstractmethod
    def generate(self, prompt: str, params: dict) -> dict[str, Any]:
        raise NotImplementedError
