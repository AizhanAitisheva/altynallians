"""Lightweight, dependency-free language detection for EN / RU / KY.

Kyrgyz uses Cyrillic plus the letters ң, ө, ү, which do not occur in Russian;
frequent Kyrgyz function words are used as a second signal.
"""
from __future__ import annotations

import re

_KY_LETTERS = set("ңөүҢӨҮ")
_KY_WORDS = {"жана", "үчүн", "менен", "боюнча", "болуп", "деп", "киргизилди", "облусунда", "өкмөт", "тоо"}
_CYR = re.compile(r"[а-яА-ЯёЁңөүҢӨҮ]")
_LAT = re.compile(r"[a-zA-Z]")


def detect_language(text: str) -> str:
    if not text or not text.strip():
        return "unknown"
    cyr = len(_CYR.findall(text))
    lat = len(_LAT.findall(text))
    if cyr == 0 and lat == 0:
        return "unknown"
    if cyr > lat:
        words = set(re.findall(r"\w+", text.lower()))
        if any(ch in _KY_LETTERS for ch in text) or len(words & _KY_WORDS) >= 2:
            return "ky"
        return "ru"
    return "en"
