"""
Task definition for the default benchmark task: structured extraction from
free-text automotive/industrial spare-part listings (German/Turkish/English).

Keeping the prompt text and the output schema in one file (rather than
splitting prompt into config/ and schema into src/) means the two can never
drift apart silently - if a field is renamed here, the schema breaks loudly
instead of the prompt and validator disagreeing at runtime.
"""

from typing import Literal, Optional

from pydantic import BaseModel

TASK_NAME = "parts_extraction"

# Field rules are spelled out explicitly rather than left implicit, because
# the whole point of this task is that they're easy for a model to get
# wrong by default (see README: brand trap, condition tie-breaks, etc.).
PROMPT_TEMPLATE = """You are an information-extraction system for an automotive/industrial spare-parts marketplace. Listings are written in German, Turkish, or English, sometimes mixed.

Extract exactly the following five fields from the listing below and return ONLY a single strict JSON object with these keys - no prose, no markdown code fences, no explanation.

- "category": the type of part (e.g. "brake disc", "oil filter", "clutch kit"), in English.
- "brand": the PART's own manufacturer (e.g. Bosch, NGK, Febi Bilstein, Sachs, Valeo, Mahle, Brembo, Mann Filter, Continental, Hella, TRW, SKF).
  A VEHICLE brand (BMW, Audi, Mercedes, VW, Opel, Ford, Fiat, ...) mentioned only to say which car the part fits is NOT the part brand.
  If the text says "X muadili" / "equivalent to X", X is NOT the brand - it is only a compatibility reference.
  If no part brand is stated anywhere, use "unknown".
- "part_number": the manufacturer part number exactly as written (keep dots, slashes, and dashes), or null if none is given.
- "condition": one of "new", "used", "unknown".
  - "new": no signs of installation/use, even if the box has been opened.
  - "used": any trade-jargon signal of prior use (e.g. "gebraucht", "çıkma/sökme", "temiz" meaning used-but-clean).
  - "unknown": use this whenever the text gives no clear signal. Do NOT default to "new" just because nothing suggests wear.
- "language": one of "tr", "de", "en" - the primary language of the listing text.

Listing:
{input_text}

Return only the JSON object, nothing else."""


def build_prompt(input_text: str) -> str:
    return PROMPT_TEMPLATE.format(input_text=input_text)


class PartExtraction(BaseModel):
    """Expected output schema. Adapters return raw text; the scorer
    (Phase 2) is responsible for parsing model output into this model."""

    category: str
    brand: str
    part_number: Optional[str] = None
    condition: Literal["new", "used", "unknown"]
    language: Literal["tr", "de", "en"]
