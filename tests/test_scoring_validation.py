import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.validation import validate_extraction


def test_valid_json_matching_schema():
    raw = ('{"category": "brake disc", "brand": "Brembo", "part_number": '
           '"09.A455.11", "condition": "new", "language": "de"}')
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is True
    assert parsed["brand"] == "Brembo"


def test_unparseable_text_is_invalid():
    parsed, is_valid = validate_extraction("not json at all")
    assert is_valid is False
    assert parsed is None


def test_truncated_json_is_invalid():
    # e.g. a reasoning model that hit max_tokens mid-answer.
    parsed, is_valid = validate_extraction('{"category": "brake disc", "bra')
    assert is_valid is False
    assert parsed is None


def test_valid_json_outside_schema_vocab_is_invalid():
    raw = ('{"category": "x", "brand": "y", "part_number": null, '
           '"condition": "brand_new", "language": "de"}')  # "brand_new" not in enum
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is False


def test_valid_json_missing_required_key_is_invalid():
    # part_number has a default (None) and may be omitted; category does not.
    raw = '{"brand": "y", "condition": "new", "language": "de"}'
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is False


def test_none_raw_text_is_invalid():
    parsed, is_valid = validate_extraction(None)
    assert is_valid is False
    assert parsed is None


def test_json_array_instead_of_object_is_invalid():
    parsed, is_valid = validate_extraction('["brake disc", "Brembo"]')
    assert is_valid is False
