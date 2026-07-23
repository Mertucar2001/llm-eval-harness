"""
JSON/schema validity is tracked as its own metric, separate from field
accuracy (README rule #3): a model that returns unparseable text, or valid
JSON that doesn't match the expected schema (wrong types, condition/language
outside the fixed vocab, missing keys), failed in a specific, trackable way
- it is not a crash, and it is not silently scored as "every field wrong".

Design choice: invalid output is EXCLUDED from field-accuracy/F1
denominators rather than counted as wrong on every field. Counting it as
"wrong" would double-penalize the same failure (once in json_validity_rate,
again in every per-field metric) and would let a model's format failures
quietly drag down field-level numbers that are supposed to measure
extraction quality, not compliance. json_validity_rate is reported
separately so a model that skips the format entirely is still clearly
visible - it just isn't blended into numbers that mean something else.
"""

import json
from typing import Any, Optional

from pydantic import ValidationError

from src.tasks.parts_extraction import PartExtraction


def validate_extraction(raw_text: Optional[str]) -> tuple[Optional[dict[str, Any]], bool]:
    """Returns (normalized_dict, is_valid). is_valid requires BOTH: raw_text
    parses as JSON, AND the parsed object satisfies PartExtraction (right
    keys, condition/language in their fixed vocab). On failure, returns
    (None, False) - the caller excludes it from field-level scoring."""
    if raw_text is None:
        return None, False
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(data, dict):
        return None, False
    try:
        model = PartExtraction.model_validate(data)
    except ValidationError:
        return None, False
    return model.model_dump(), True
