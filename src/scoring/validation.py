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

Phase 5 finding: the prompt explicitly says "no markdown code fences", but
Claude Haiku 4.5 wraps every single response in ```json ... ``` anyway
(reproduced on all 99 calls of a real n_runs=3 pass) - its actual
extractions were correct, just invisible to a bare json.loads, which made
every one of its calls score as 0% valid before this fix. Stripping one
optional wrapping fence before parsing is standard, uncontroversial harness
hygiene (most models exhibit this habit somewhere), not a scoring
concession: it doesn't change what counts as a correct extraction, only
what counts as "the model attempted JSON at all".
"""

import json
import re
from typing import Any, Optional

from pydantic import ValidationError

from src.tasks.parts_extraction import PartExtraction

# Matches an entire response that is just one ```/```json ... ``` fence
# around otherwise-valid content, optional surrounding whitespace. Deliberately
# anchored to the WHOLE string (not just a leading marker) so it never
# strips a fence out of the middle of genuinely broken output.
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)


def _strip_code_fence(text: str) -> str:
    match = _CODE_FENCE_RE.match(text)
    return match.group(1) if match else text


def validate_extraction(raw_text: Optional[str]) -> tuple[Optional[dict[str, Any]], bool]:
    """Returns (normalized_dict, is_valid). is_valid requires BOTH: raw_text
    parses as JSON, AND the parsed object satisfies PartExtraction (right
    keys, condition/language in their fixed vocab). On failure, returns
    (None, False) - the caller excludes it from field-level scoring."""
    if raw_text is None:
        return None, False
    try:
        data = json.loads(_strip_code_fence(raw_text))
    except (json.JSONDecodeError, TypeError):
        return None, False
    if not isinstance(data, dict):
        return None, False
    try:
        model = PartExtraction.model_validate(data)
    except ValidationError:
        return None, False
    return model.model_dump(), True
