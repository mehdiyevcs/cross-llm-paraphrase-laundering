"""Article preprocessing helpers.

Each public function is pure (no side effects, no I/O). Together they
implement the preprocessing rules declared in configs/datasets.yaml:
    - strip URLs
    - replace publisher names with the [PUB] token
    - strip Reuters or AP datelines
    - normalise whitespace
"""

from __future__ import annotations

import re
from typing import Optional

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

DATELINE_PATTERNS = [
    re.compile(r"^[A-Z][A-Z\s,]+\s*\([A-Za-z\s/]+\)\s*[-–—]\s*", re.MULTILINE),
    re.compile(r"^[A-Z][A-Z\s,]+,\s*[A-Z][a-z]+\s+\d+\s*\([A-Za-z\s/]+\)\s*[-–—]\s*", re.MULTILINE),
    re.compile(r"^\([Rr]euters\)\s*[-–—]\s*", re.MULTILINE),
    re.compile(r"^\(AP\)\s*[-–—]\s*", re.MULTILINE),
]

WHITESPACE_PATTERN = re.compile(r"\s+")


def strip_urls(text: str) -> str:
    return URL_PATTERN.sub(" ", text)


def strip_publisher(text: str, publishers: list[str], pub_token: str = "[PUB]") -> str:
    """Replace each named publisher with the pub_token. Case-insensitive
    whole-word replacement to avoid clipping mid-word.
    """
    if not publishers:
        return text
    out = text
    for pub in publishers:
        if not pub:
            continue
        pattern = re.compile(r"\b" + re.escape(pub) + r"\b", re.IGNORECASE)
        out = pattern.sub(pub_token, out)
    return out


def strip_dateline(text: str) -> str:
    out = text
    for pattern in DATELINE_PATTERNS:
        out = pattern.sub("", out)
    return out


def normalise_whitespace(text: str) -> str:
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def word_count(text: str) -> int:
    return len(text.split())


def preprocess_article(
    text: str,
    publishers: Optional[list[str]] = None,
    pub_token: str = "[PUB]",
    do_strip_urls: bool = True,
    do_strip_publisher: bool = True,
    do_strip_dateline: bool = True,
    do_normalise_whitespace: bool = True,
) -> str:
    out = text
    if do_strip_urls:
        out = strip_urls(out)
    if do_strip_publisher and publishers:
        out = strip_publisher(out, publishers, pub_token)
    if do_strip_dateline:
        out = strip_dateline(out)
    if do_normalise_whitespace:
        out = normalise_whitespace(out)
    return out


def length_passes_filter(text: str, min_words: int, max_words: int) -> bool:
    n = word_count(text)
    return min_words <= n <= max_words
