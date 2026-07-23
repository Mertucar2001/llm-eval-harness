"""
Adapter tests against a mocked `requests.post` - no real network, no spend,
no API keys required. Covers: a normal success response, retry-then-succeed
on a transient 429, immediate failure (no retries) on a stale/bad model id,
and the missing-API-key failure raised at construction time.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters.groq_adapter import GroqAdapter
from src.adapters.openai_compatible import AdapterError
from src.adapters.openrouter_adapter import OpenRouterAdapter


def _make_response(status_code, json_body=None, text="", headers=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.text = text
    if json_body is not None:
        resp.json.return_value = json_body
    else:
        resp.json.side_effect = ValueError("no json body")
    return resp


@pytest.fixture
def groq_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


@pytest.fixture
def openrouter_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def test_missing_api_key_raises_adapter_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(AdapterError, match="GROQ_API_KEY"):
        GroqAdapter(
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            model="llama-3.3-70b-versatile",
        )


def test_successful_call_returns_expected_shape(groq_env):
    success_body = {
        "model": "llama-3.3-70b-versatile",
        "choices": [{"message": {"content": '{"category": "brake disc"}'}}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 7},
    }
    adapter = GroqAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model="llama-3.3-70b-versatile",
    )
    with patch("src.adapters.openai_compatible.requests.post") as mock_post:
        mock_post.return_value = _make_response(200, json_body=success_body)
        result = adapter.generate("some prompt", {"temperature": 0.0, "max_tokens": 300})

    assert result["text"] == '{"category": "brake disc"}'
    assert result["input_tokens"] == 42
    assert result["output_tokens"] == 7
    assert result["latency_ms"] >= 0
    assert result["raw"] == success_body
    mock_post.assert_called_once()


def test_retries_on_429_then_succeeds(groq_env):
    success_body = {
        "model": "llama-3.3-70b-versatile",
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    adapter = GroqAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model="llama-3.3-70b-versatile",
        max_attempts=3,
        base_delay_s=0.001,
    )
    with patch("src.adapters.openai_compatible.requests.post") as mock_post, \
         patch("src.adapters.openai_compatible.time.sleep"):
        mock_post.side_effect = [
            _make_response(429, json_body={"error": {"message": "rate limited"}}),
            _make_response(200, json_body=success_body),
        ]
        result = adapter.generate("prompt", {})

    assert result["text"] == "{}"
    assert mock_post.call_count == 2


def test_exhausted_retries_raises_adapter_error(groq_env):
    adapter = GroqAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model="llama-3.3-70b-versatile",
        max_attempts=2,
        base_delay_s=0.001,
    )
    with patch("src.adapters.openai_compatible.requests.post") as mock_post, \
         patch("src.adapters.openai_compatible.time.sleep"):
        mock_post.return_value = _make_response(
            503, json_body={"error": {"message": "server error"}}
        )
        with pytest.raises(AdapterError, match="HTTP 503"):
            adapter.generate("prompt", {})

    assert mock_post.call_count == 2


def test_bad_model_id_fails_immediately_with_docs_hint(openrouter_env):
    adapter = OpenRouterAdapter(
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        model="totally/not-a-real-model:free",
        max_attempts=4,
        base_delay_s=0.001,
    )
    with patch("src.adapters.openai_compatible.requests.post") as mock_post:
        mock_post.return_value = _make_response(
            404,
            json_body={"error": {"message": "No endpoints found for model"}},
        )
        with pytest.raises(AdapterError, match="openrouter.ai/models"):
            adapter.generate("prompt", {})

    # Not a transient error - must fail on the first attempt, no retries.
    assert mock_post.call_count == 1


def test_repeated_network_errors_raise_generic_exhausted_message(groq_env):
    adapter = GroqAdapter(
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model="llama-3.3-70b-versatile",
        max_attempts=3,
        base_delay_s=0.001,
    )
    with patch("src.adapters.openai_compatible.requests.post") as mock_post, \
         patch("src.adapters.openai_compatible.time.sleep"):
        mock_post.side_effect = requests.exceptions.ConnectionError("connection refused")
        with pytest.raises(AdapterError, match="exhausted 3 attempts"):
            adapter.generate("prompt", {})

    assert mock_post.call_count == 3
