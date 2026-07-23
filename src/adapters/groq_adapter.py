"""Groq adapter - OpenAI-compatible API, free-tier hosted open models."""

from src.adapters.openai_compatible import OpenAICompatibleAdapter


class GroqAdapter(OpenAICompatibleAdapter):
    name = "groq"

    def __init__(self, base_url: str, api_key_env: str, model: str, **kwargs):
        super().__init__(
            name="groq",
            base_url=base_url,
            api_key_env=api_key_env,
            model=model,
            docs_hint=(
                "Check https://console.groq.com/docs/models for a current "
                "model id and update config/config.yaml."
            ),
            **kwargs,
        )
