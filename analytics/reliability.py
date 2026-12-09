"""Data Reliability Score  R_i = 0.5 Q_i + 0.3 C_i + 0.2 F_i   (section 9)

Q_i source reliability · C_i independent confirmation · F_i completeness.
This is a transparent reliability SCORE, not a calibrated probability.
"""
from __future__ import annotations

import pandas as pd

import config


def completeness(title: str, text: str, url: str, published_at) -> float:
    f = 0.25 if title and str(title).strip() else 0.0
    f += 0.35 * min(1.0, len(str(text or "")) / 250.0)
    f += 0.2 if url else 0.0
    f += 0.2 if pd.notna(published_at) and str(published_at) else 0.0
    return round(min(1.0, f), 3)


def confirmation(n_independent_other_sources: int) -> float:
    """0 = single source, 0.5 = one independent confirmation, 1.0 = two or more."""
    return min(1.0, max(0, n_independent_other_sources) / 2.0)


def reliability_score(q: float, c: float, f: float, weights: dict | None = None) -> float:
    w = weights or config.RELIABILITY_WEIGHTS
    return round(w["source"] * q + w["confirmation"] * c + w["completeness"] * f, 4)


def reliability_status(q: float, n_other: int, f: float) -> str:
    if f < 0.5:
        return "incomplete"
    if q < 0.5:
        return "unverified"            # never promoted to fact, even if similar reports exist
    if q >= 0.95:
        return "verified"              # official primary source
    if n_other >= 1:
        return "corroborated"
    return "single-source"


STATUS_LABELS = {
    "verified": "Подтверждено (официальный источник)",
    "corroborated": "Подтверждено несколькими источниками",
    "single-source": "Один источник",
    "unverified": "Не проверено — это сигнал, а не факт",
    "incomplete": "Неполные данные",
}


def add_reliability(df: pd.DataFrame) -> pd.DataFrame:
    """Adds confirmation, completeness, reliability, reliability_status columns.

    Independent confirmations are other sources (Q >= 0.4) in the same event
    cluster; repeated reports from the same source do not count.
    """
    out = df.copy()
    n_other = []
    for _, row in out.iterrows():
        peers = out[(out["cluster_id"] == row["cluster_id"]) & (out["source_id"] != row["source_id"])
                    & (out["source_reliability"] >= 0.4)]
        n_other.append(int(peers["source_id"].nunique()))
    out["n_confirmations"] = n_other
    out["confirmation"] = [confirmation(n) for n in n_other]
    out["completeness"] = [completeness(t, x, u, p) for t, x, u, p in
                           zip(out["title"], out["text"], out["url"], out["published_at"])]
    out["reliability"] = [reliability_score(q, c, f) for q, c, f in
                          zip(out["source_reliability"], out["confirmation"], out["completeness"])]
    out["reliability_status"] = [reliability_status(q, n, f) for q, n, f in
                                 zip(out["source_reliability"], n_other, out["completeness"])]
    return out
