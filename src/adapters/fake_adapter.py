"""
Offline stand-in for a real model adapter. Returns deterministic,
heuristic-based extractions with NO network call, so the rest of the
pipeline (runner, and later scoring/storage) can be built and tested for
free and fully offline.

The heuristics are intentionally simplistic and sometimes wrong - e.g. it
does not reliably resist the vehicle-brand trap, and part numbers/brand
casing come out exactly as matched rather than normalized. That's on
purpose: Phase 2's scorer needs genuinely fallible input to prove it
actually catches these cases, not just a rubber-stamp pipeline.
"""

import json
import re
import time
from typing import Any, Optional

from src.adapters.base import BaseAdapter

# Mirrors the locked ground-truth distinction between part brands and
# vehicle brands (see README). This fake adapter deliberately does NOT
# apply the "vehicle brand is never the part brand" rule reliably -
# see module docstring.
_PART_BRANDS = [
    "bosch", "ngk", "febi bilstein", "febi", "sachs", "valeo", "mahle",
    "brembo", "mann filter", "mann-filter", "continental", "hella", "trw", "skf",
]
_VEHICLE_BRANDS = [
    "bmw", "audi", "mercedes", "vw", "volkswagen", "opel", "ford", "fiat",
    "golf", "renault", "peugeot", "toyota", "citroen",
]

_CATEGORY_KEYWORDS = {
    "brake disc": ["bremsscheibe", "brake disc", "fren diski", "fren diski"],
    "oil filter": ["olfilter", "ölfilter", "oil filter", "yag filtresi", "yağ filtresi"],
    "clutch kit": ["kupplung", "clutch", "debriyaj"],
    "shock absorber": [
        "stossdaempfer", "stoßdämpfer", "shock absorber",
        "amortisor", "amortisör",
    ],
    "turbocharger": ["turbo"],
}

_USED_SIGNALS = [
    "gebraucht", "used", "sokme", "sökme", "cikma", "çıkma",
    "temiz", "az kullanilmis", "az kullanılmış",
]
_NEW_SIGNALS = ["neu", "new", "sifir", "sıfır", "unbenutzt", "sealed", "orjinal"]

_LANG_MARKERS = {
    "de": ["neu", "gebraucht", "und", "fur", "für", "stossdaempfer", "stoßdämpfer"],
    "tr": [
        "icin", "için", "marka", "parca", "parça", "sokme",
        "sökme", "sifir", "sıfır",
    ],
    "en": ["for", "brand", "new", "used", "part"],
}

# Matches alnum "words" that may contain internal . / - (e.g. "W712/75",
# "09.A455.11"), which is exactly what a real part number looks like.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[./-][A-Za-z0-9]+)*")
# Matches a run of 2+ whitespace-separated pure-digit groups, e.g.
# "3000 990 073" - a part number a listing wrote with spaces in it.
_DIGIT_RUN_RE = re.compile(r"\b\d{2,}(?:\s+\d{2,}){1,}\b")


def _find_category(text_lower: str) -> str:
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return category
    return "unknown part"


def _find_brand(text_lower: str) -> str:
    for brand in _PART_BRANDS:
        if brand in text_lower:
            return "Mann Filter" if brand == "mann filter" else brand.title()
    # No part brand found - naively surfaces a vehicle brand/model if
    # present instead of "unknown". This is the brand-trap failure mode
    # Phase 2 scoring is meant to catch, reproduced on purpose.
    for brand in _VEHICLE_BRANDS:
        if brand in text_lower:
            return brand.upper() if len(brand) <= 3 else brand.title()
    return "unknown"


def _find_part_number(text: str) -> Optional[str]:
    for token in _TOKEN_RE.findall(text):
        has_digit = any(c.isdigit() for c in token)
        has_separator_or_letter = not token.isdigit()
        if has_digit and has_separator_or_letter and len(token) >= 4:
            return token
    match = _DIGIT_RUN_RE.search(text)
    return match.group(0) if match else None


def _find_condition(text_lower: str) -> str:
    if any(sig in text_lower for sig in _USED_SIGNALS):
        return "used"
    if any(sig in text_lower for sig in _NEW_SIGNALS):
        return "new"
    return "unknown"


def _find_language(text_lower: str) -> str:
    scores = {
        lang: sum(text_lower.count(marker) for marker in markers)
        for lang, markers in _LANG_MARKERS.items()
    }
    best_lang = max(scores, key=scores.get)
    return best_lang if scores[best_lang] > 0 else "en"


def _extract_listing_text(prompt: str) -> str:
    """Pulls the raw listing back out of the rendered prompt template,
    so heuristics run on the plain listing rather than instruction text."""
    marker = "Listing:\n"
    if marker in prompt:
        return prompt.split(marker, 1)[1].rsplit("\n\nReturn only", 1)[0].strip()
    return prompt


class FakeAdapter(BaseAdapter):
    """No-network adapter. Deterministic given the same input string."""

    name = "fake"

    def generate(self, prompt: str, params: dict) -> dict[str, Any]:
        start = time.perf_counter()

        listing_text = _extract_listing_text(prompt)
        text_lower = listing_text.lower()

        extraction = {
            "category": _find_category(text_lower),
            "brand": _find_brand(text_lower),
            "part_number": _find_part_number(listing_text),
            "condition": _find_condition(text_lower),
            "language": _find_language(text_lower),
        }
        text_out = json.dumps(extraction, ensure_ascii=False)

        elapsed_ms = (time.perf_counter() - start) * 1000
        # Real elapsed time here is near-zero (no network call). Add a
        # deterministic, input-size-dependent offset so downstream latency
        # handling (Phase 3+) has a plausible non-zero number to work with,
        # without an actual sleep() slowing down every test run.
        simulated_latency_ms = 80.0 + min(len(prompt), 2000) * 0.15

        return {
            "text": text_out,
            # Word count as a cheap, deterministic token-count proxy - good
            # enough for Phase 1 wiring. Real adapters report actual
            # provider-reported token usage instead.
            "input_tokens": len(prompt.split()),
            "output_tokens": len(text_out.split()),
            "latency_ms": round(simulated_latency_ms + elapsed_ms, 2),
            "raw": {"adapter": "fake", "params": params, "prompt_chars": len(prompt)},
        }
