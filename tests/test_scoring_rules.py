import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.scoring.rules import HARD_TAGS, difficulty, fields_match, normalize_part_number


def test_normalize_part_number_strips_internal_spaces():
    assert normalize_part_number("3000 990 073") == "3000990073"


def test_normalize_part_number_preserves_slash():
    assert normalize_part_number("W712/75") == "W712/75"


def test_normalize_part_number_preserves_dots_and_hyphens():
    assert normalize_part_number("09.A455.11") == "09.A455.11"
    assert normalize_part_number("BKR6E-11") == "BKR6E-11"


def test_normalize_part_number_null_stays_null():
    assert normalize_part_number(None) is None


def test_null_part_number_never_matches_empty_string():
    assert fields_match("part_number", None, "") is False
    assert fields_match("part_number", "", None) is False


def test_brand_and_category_case_insensitive_and_trimmed():
    assert fields_match("brand", "  Bosch ", "bosch") is True
    assert fields_match("category", "Brake Disc", "brake disc") is True


def test_brand_hyphen_and_space_are_equivalent():
    # "Mann-Filter" (listing spelling) and "Mann Filter" (ground-truth
    # spelling) name the same brand - hyphen/space is a formatting
    # difference, not a brand-recognition failure. Brand-only: category
    # does NOT get this treatment.
    assert fields_match("brand", "Mann Filter", "Mann-Filter") is True
    assert fields_match("brand", "mann-filter", "MANN FILTER") is True
    assert fields_match("category", "brake-disc", "brake disc") is False


def test_condition_and_language_exact_fixed_vocab():
    assert fields_match("condition", "new", "new") is True
    assert fields_match("condition", "new", "used") is False
    assert fields_match("language", "tr", "tr") is True


def test_difficulty_hard_if_any_hard_tag():
    assert difficulty(["brand_trap"]) == "hard"
    assert difficulty(["multilingual", "easy"]) == "hard"
    assert difficulty(["easy"]) == "easy"
    assert difficulty([]) == "easy"


def test_hard_tags_match_locked_readme_rule():
    assert HARD_TAGS == {
        "brand_trap", "multilingual", "missing_field",
        "no_partnumber", "noisy_format", "ambiguous",
    }
