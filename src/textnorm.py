"""
textnorm.py
One shared text normalizer, used both to validate the downloaded guideline
text and to match answer markers inside model responses, so the two
checks always agree on what counts as "the same phrase".
"""
import re

_DASHES = re.compile(r"[‐‑‒–—−]")
_PUNCT = re.compile(r"[():;,\"“”‘’\[\]*]")
_SPACE = re.compile(r"\s+")


def norm(text: str) -> str:
    """Lowercase, unify dashes, drop light punctuation, collapse spaces.
    Keeps '.', '%', '-' and '/' because markers such as '0.4 to 0.8',
    '10%', '20 pack-year' and 'BRCA1/2' depend on them."""
    if not text:
        return ""
    t = text.replace(" ", " ").replace("≥", ">=").replace("≤", "<=")
    t = _DASHES.sub("-", t.lower())
    t = _PUNCT.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def contains_any(text: str, phrases) -> bool:
    """True if any phrase (normalized) occurs in text (normalized)."""
    t = norm(text)
    return any(norm(p) in t for p in phrases if p)


def missing_phrases(text: str, phrases) -> list:
    """Phrases from `phrases` that do NOT occur in `text`."""
    t = norm(text)
    return [p for p in phrases if norm(p) not in t]
