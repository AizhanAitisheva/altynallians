"""Extractive summaries (deterministic, no external AI service)."""
from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[.!?])\s+")


def first_sentences(text: str, n: int = 1, max_chars: int = 240) -> str:
    sents = [s.strip() for s in _SENT.split(text or "") if s.strip()]
    out = " ".join(sents[:n])
    return out if len(out) <= max_chars else out[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def fmt_index(v) -> str:
    from utils.labels import ru_num

    return "—" if v is None else ru_num(v)


def fmt_change(cur, prev) -> str:
    from utils.labels import change_words

    if cur is None or prev is None:
        return "сравнить не с чем"
    return change_words(cur - prev) + " за сутки"
