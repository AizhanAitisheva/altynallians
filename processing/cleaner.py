"""Text cleaning and normalisation."""
from __future__ import annotations

import html
import re
import unicodedata

from bs4 import BeautifulSoup

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s\-%/]", re.UNICODE)


def strip_html(text: str) -> str:
    if not text:
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    return html.unescape(text)


def clean_text(text: str) -> str:
    """Remove markup, control characters and redundant whitespace."""
    text = strip_html(text or "")
    text = unicodedata.normalize("NFC", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    text = text.replace("–", "-").replace("—", "-").replace(" ", " ")
    return _WS.sub(" ", text).strip()


def normalize_for_matching(text: str) -> str:
    """Lower-case, punctuation-free text with padding spaces for term matching."""
    t = clean_text(text).lower().replace("ё", "е")
    t = _PUNCT.sub(" ", t)
    return " " + _WS.sub(" ", t).strip() + " "


def normalize_title(title: str) -> str:
    return normalize_for_matching(title).strip()
