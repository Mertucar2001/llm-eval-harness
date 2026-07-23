"""
Locked ground-truth rules (see README) as pure functions: normalization,
per-field comparison, and the easy/hard difficulty split. Nothing here
touches SQLite or a model - these are the rules a human grader would apply
by hand, made deterministic and testable in isolation.
"""

import re
from typing import Any, Optional

FIELDS = ["category", "brand", "part_number", "condition", "language"]

# An example is "hard" if it carries any of these tags; "easy" otherwise.
# Matches README's locked rule #6 exactly.
HARD_TAGS = {
    "brand_trap", "multilingual", "missing_field",
    "no_partnumber", "noisy_format", "ambiguous",
}

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_part_number(value: Optional[str]) -> Optional[str]:
    """Strip internal spaces, preserve `.` `/` `-` and everything else.
    "3000 990 073" -> "3000990073"; "W712/75" is unchanged. null <-> null
    only (never equal to any string, including "")."""
    if value is None:
        return None
    return _WHITESPACE_RE.sub("", value.strip())


def normalize_text_field(value: Optional[str]) -> Optional[str]:
    """category: case-insensitive, trimmed."""
    if value is None:
        return None
    return value.strip().lower()


def normalize_brand(value: Optional[str]) -> Optional[str]:
    """brand ONLY: case-insensitive, trimmed, AND hyphen/space equivalent -
    "Mann-Filter" == "Mann Filter" == "mann filter". Brand matching is
    meant to measure whether the model recognized the right manufacturer,
    not whether it reproduced the listing's own punctuation: the dataset's
    ground truth spells it "Mann Filter" while listing text often says
    "Mann-Filter" (or vice versa for other brands) - same brand, and
    scoring it as a mismatch over a hyphen would penalize brand
    recognition for a formatting difference that isn't one. This does NOT
    apply to category (rule scope is brand-only)."""
    if value is None:
        return None
    text = value.strip().lower().replace("-", " ")
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_enum_field(value: Optional[str]) -> Optional[str]:
    """condition/language: fixed vocab, exact match aside from incidental
    whitespace - no case-folding, since the schema already specifies exact
    lowercase tokens ("new"/"used"/"unknown", "tr"/"de"/"en")."""
    if value is None:
        return None
    return value.strip() if isinstance(value, str) else value


_NORMALIZERS = {
    "category": normalize_text_field,
    "brand": normalize_brand,
    "part_number": normalize_part_number,
    "condition": normalize_enum_field,
    "language": normalize_enum_field,
}


def normalize_field(field: str, value: Any) -> Any:
    return _NORMALIZERS[field](value)


def normalize_extraction(extraction: dict[str, Any]) -> dict[str, Any]:
    """Applies the field-appropriate normalizer to every field of a full
    extraction dict (model output or ground truth) - the rules say to
    normalize BOTH sides identically before comparing."""
    return {field: normalize_field(field, extraction.get(field)) for field in FIELDS}


def fields_match(field: str, predicted: Any, expected: Any) -> bool:
    return normalize_field(field, predicted) == normalize_field(field, expected)


def difficulty(tags: list[str]) -> str:
    return "hard" if any(tag in HARD_TAGS for tag in tags) else "easy"
