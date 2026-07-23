import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cost import compute_cost, load_pricing

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "pricing.yaml"


def test_load_pricing_reads_real_config():
    pricing = load_pricing(str(CONFIG_PATH))
    assert "fake" in pricing
    assert pricing["fake"]["input_per_million"] == 0.0


def test_compute_cost_zero_priced_model():
    pricing = {"fake": {"input_per_million": 0.0, "output_per_million": 0.0}}
    assert compute_cost(pricing, "fake", 1000, 500) == 0.0


def test_compute_cost_known_pricing():
    pricing = {"paid-model": {"input_per_million": 10.0, "output_per_million": 30.0}}
    # 500,000 input tokens @ $10/1M = $5; 200,000 output tokens @ $30/1M = $6.
    cost = compute_cost(pricing, "paid-model", 500_000, 200_000)
    assert cost == 11.0


def test_compute_cost_unknown_model_defaults_to_zero():
    pricing = {"fake": {"input_per_million": 0.0, "output_per_million": 0.0}}
    assert compute_cost(pricing, "some-unpriced-model", 1000, 1000) == 0.0
