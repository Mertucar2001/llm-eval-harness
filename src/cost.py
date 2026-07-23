"""
Turns token counts into a dollar cost using config/pricing.yaml, keyed by
model id (not provider/adapter name) so a price change never touches
adapter or runner code.
"""

from typing import Any

import yaml


def load_pricing(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def compute_cost(
    pricing: dict[str, Any], model: str, input_tokens: int, output_tokens: int
) -> float:
    prices = pricing.get(model)
    if not prices:
        return 0.0
    input_price = prices.get("input_per_million", 0.0)
    output_price = prices.get("output_per_million", 0.0)
    return (input_tokens / 1_000_000) * input_price + (
        output_tokens / 1_000_000
    ) * output_price
