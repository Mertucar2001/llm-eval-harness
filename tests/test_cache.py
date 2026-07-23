import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache import ResponseCache, make_cache_key


def test_cache_key_is_deterministic():
    key1 = make_cache_key("groq", "llama-3.3-70b-versatile", 0.0, 300, "prompt", "input")
    key2 = make_cache_key("groq", "llama-3.3-70b-versatile", 0.0, 300, "prompt", "input")
    assert key1 == key2


def test_cache_key_differs_on_any_input_field():
    base = make_cache_key("groq", "model-a", 0.0, 300, "prompt", "input")
    assert base != make_cache_key("openrouter", "model-a", 0.0, 300, "prompt", "input")
    assert base != make_cache_key("groq", "model-b", 0.0, 300, "prompt", "input")
    assert base != make_cache_key("groq", "model-a", 0.5, 300, "prompt", "input")
    assert base != make_cache_key("groq", "model-a", 0.0, 400, "prompt", "input")
    assert base != make_cache_key("groq", "model-a", 0.0, 300, "other prompt", "input")
    assert base != make_cache_key("groq", "model-a", 0.0, 300, "prompt", "other input")


def test_miss_returns_none(tmp_path):
    cache = ResponseCache(str(tmp_path / "cache"))
    assert cache.get("nonexistent-key") is None


def test_set_then_get_round_trip(tmp_path):
    cache = ResponseCache(str(tmp_path / "cache"))
    value = {"text": "{}", "input_tokens": 1, "output_tokens": 1, "latency_ms": 1.0, "raw": {}}
    cache.set("key1", value)
    assert cache.get("key1") == value


def test_separate_cache_dirs_do_not_collide(tmp_path):
    cache_a = ResponseCache(str(tmp_path / "a"))
    cache_b = ResponseCache(str(tmp_path / "b"))
    cache_a.set("key1", {"text": "A"})
    assert cache_b.get("key1") is None
