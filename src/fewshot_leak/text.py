"""Text normalization and n-gram helpers shared by every check."""

from __future__ import annotations

import hashlib
import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)


def words(text: str) -> list[str]:
    """Lower-cased word tokens after NFKC normalization; punctuation is dropped."""
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def normalize(text: str) -> str:
    return " ".join(words(text))


def content_hash(text: str) -> str:
    """Stable id for a text: equal after normalization means equal hash."""
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def find_sublist(haystack: list[str], needle: list[str], start: int = 0) -> int:
    """Index of the first occurrence of ``needle`` in ``haystack`` at or after ``start``."""
    if not needle:
        return -1
    first = needle[0]
    m = len(needle)
    for i in range(start, len(haystack) - m + 1):
        if haystack[i] == first and haystack[i:i + m] == needle:
            return i
    return -1


def rfind_sublist(haystack: list[str], needle: list[str]) -> int:
    """Index of the last occurrence of ``needle`` in ``haystack``."""
    m = len(needle)
    if not m:
        return -1
    for i in range(len(haystack) - m, -1, -1):
        if haystack[i:i + m] == needle:
            return i
    return -1
