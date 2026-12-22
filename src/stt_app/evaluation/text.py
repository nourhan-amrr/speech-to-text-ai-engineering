"""Transcript normalisation applied before scoring."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable


def normalize_notebook(text: str) -> str:
    """The original notebook's ``clean_text``, kept to reproduce its numbers."""
    return re.sub(r"[^\w\s']", "", text.lower())


def normalize_standard(text: str) -> str:
    """Lowercase, split hyphenated words, drop punctuation and collapse spaces.

    Unlike the notebook version, "face-to-face" matches "face to face". Combining
    marks (for example Arabic diacritics) are removed rather than splitting words.
    """
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")
    text = re.sub(r"[-\u2010-\u2015/]", " ", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^\w\s']|_", "", text)
    return " ".join(text.split())


NORMALIZERS: dict[str, Callable[[str], str]] = {
    "standard": normalize_standard,
    "notebook": normalize_notebook,
}
