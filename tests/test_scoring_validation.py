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


def test_json_wrapped_in_markdown_fence_is_valid():
    """The real Claude Haiku 4.5 case: the prompt says "no markdown code
    fences", but the model wraps its answer in one anyway on every call.
    The wrapped content is otherwise-correct JSON and must be scored as
    such, not as a total parse failure."""
    raw = (
        '```json\n{\n  "category": "brake disc",\n  "brand": "Brembo",\n'
        '  "part_number": "09.A455.11",\n  "condition": "new",\n'
        '  "language": "de"\n}\n```'
    )
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is True
    assert parsed["brand"] == "Brembo"


def test_json_wrapped_in_bare_fence_without_json_tag_is_valid():
    raw = '```\n{"category": "c", "brand": "b", "part_number": null, "condition": "new", "language": "en"}\n```'
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is True


def test_fence_stripping_does_not_rescue_genuinely_broken_json():
    # A fence around truncated/invalid content must still fail - stripping
    # the wrapper doesn't make broken JSON inside it valid.
    raw = '```json\n{"category": "brake disc", "bra\n```'
    parsed, is_valid = validate_extraction(raw)
    assert is_valid is False
    assert parsed is None
