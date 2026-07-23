"""
Shared adapter for any provider that speaks the OpenAI chat-completions wire
format. Groq and OpenRouter both do, differing only in base_url, the env var
holding the key, and the model id - so all retry/parsing/error logic lives
here once, and GroqAdapter/OpenRouterAdapter (src/adapters/groq_adapter.py,
openrouter_adapter.py) are thin subclasses that just supply those values plus
a provider-specific docs hint for the "model id went stale" error message.
"""

import os
import random
import time
from typing import Any, Optional

import requests

from src.adapters.base import BaseAdapter

# Transient - worth retrying with backoff. Anything else (bad request, bad
# model id, auth failure) is not going to succeed on retry, so it fails
# immediately instead of burning attempts.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# Substrings seen in real "this model id doesn't exist (any more)" error
# bodies across providers. Used to give a specific, actionable error instead
# of a generic HTTP-failure message when a configured model id goes stale.
_MODEL_NOT_FOUND_MARKERS = (
    "does not exist",
    "not found",
    "not a valid model",
    "has been decommissioned",
    "no longer supported",
    "invalid model",
    "model_not_found",
    "no endpoints found",
)


class AdapterError(Exception):
    """Raised when a call fails in a way the runner should record as a
    per-row error rather than a crash - exhausted retries, a non-transient
    HTTP error, or (raised eagerly, before any call) a missing API key."""


class OpenAICompatibleAdapter(BaseAdapter):
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key_env: str,
        model: str,
        docs_hint: str,
        max_attempts: int = 4,
        base_delay_s: float = 1.0,
        timeout_s: float = 60.0,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.model = model
        self.docs_hint = docs_hint
        self.max_attempts = max_attempts
        self.base_delay_s = base_delay_s
        self.timeout_s = timeout_s

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise AdapterError(
                f"Missing required environment variable '{api_key_env}' for "
                f"the '{name}' adapter. Add it to your .env file "
                f"(see .env.example)."
            )
        self._api_key = api_key

    def generate(self, prompt: str, params: dict) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.get("temperature", 0.0),
            "max_tokens": params.get("max_tokens", 512),
        }

        last_error = "unknown error"
        for attempt in range(1, self.max_attempts + 1):
            start = time.perf_counter()
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=body,
                    timeout=self.timeout_s,
                )
            except requests.exceptions.RequestException as e:
                last_error = f"network error: {e}"
                if attempt < self.max_attempts:
                    self._sleep_backoff(attempt)
                    continue
                break

            latency_ms = (time.perf_counter() - start) * 1000

            if resp.status_code == 200:
                data = resp.json()
                message = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {}) or {}
                return {
                    "text": message,
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "latency_ms": round(latency_ms, 2),
                    "raw": data,
                }

            error_message = self._extract_error_message(resp)

            if self._is_model_not_found(resp.status_code, error_message):
                raise AdapterError(
                    f"{self.name}: model '{self.model}' was rejected by the "
                    f"API (HTTP {resp.status_code}: {error_message}). The "
                    f"configured model id is likely deprecated or "
                    f"unavailable. {self.docs_hint}"
                )

            if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_attempts:
                last_error = f"HTTP {resp.status_code}: {error_message}"
                self._sleep_backoff(attempt, resp.headers.get("Retry-After"))
                continue

            raise AdapterError(
                f"{self.name}: HTTP {resp.status_code} calling model "
                f"'{self.model}': {error_message}"
            )

        raise AdapterError(
            f"{self.name}: exhausted {self.max_attempts} attempts calling "
            f"model '{self.model}'. Last error: {last_error}"
        )

    def _sleep_backoff(self, attempt: int, retry_after: Optional[str] = None) -> None:
        if retry_after is not None:
            try:
                time.sleep(float(retry_after))
                return
            except ValueError:
                pass
        delay = self.base_delay_s * (2 ** (attempt - 1)) + random.uniform(0, 0.25)
        time.sleep(delay)

    @staticmethod
    def _extract_error_message(resp: requests.Response) -> str:
        try:
            body = resp.json()
        except ValueError:
            return resp.text[:300]
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                return str(err.get("message", err))
            if isinstance(err, str):
                return err
        return str(body)[:300]

    @staticmethod
    def _is_model_not_found(status_code: int, message: str) -> bool:
        if status_code not in (400, 404):
            return False
        lowered = message.lower()
        return any(marker in lowered for marker in _MODEL_NOT_FOUND_MARKERS)
