"""OpenRouter adapter - OpenAI-compatible API, aggregates many providers'
free-tier (`:free`-suffixed) models."""

from src.adapters.openai_compatible import OpenAICompatibleAdapter


class OpenRouterAdapter(OpenAICompatibleAdapter):
    name = "openrouter"

    def __init__(self, base_url: str, api_key_env: str, model: str, **kwargs):
        super().__init__(
            name="openrouter",
            base_url=base_url,
            api_key_env=api_key_env,
            model=model,
            docs_hint=(
                "Check https://openrouter.ai/models (filter Price: Free) "
                "for a current `:free` model id and update config/config.yaml."
            ),
            **kwargs,
        )
