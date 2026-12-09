"""Corporate Impact Index   (sections 8.5 and 8.7)

News index      I_news = Σ(I_i × W_i) / Σ W_i
Combined index  I_t    = [Σ(I_i × W_i) + Σ(E_k × W_ext_k)] / [Σ W_i + Σ W_ext_k]
(W_i here is the effective, de-duplicated weight; see news_weighting.)

Both are weighted means of values inside [−5, 5] with non-negative weights,
so the result always stays inside [−5, 5]. When the total weight is zero the
functions return None (status "insufficient data"), never an invented 0.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

MIN_EVIDENCE = 1e-6


@dataclass
class IndexResult:
    value: float | None
    total_weight: float
    n_items: int
    status: str
    components: dict = field(default_factory=dict)


def weighted_index(values, weights) -> IndexResult:
    v = np.asarray(list(values), dtype=float)
    w = np.asarray(list(weights), dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if np.any(w[np.isfinite(w)] < 0):
        raise ValueError("weights must be non-negative")
    total = float(w[mask].sum())
    if total <= MIN_EVIDENCE:
        return IndexResult(None, 0.0, 0, "insufficient data")
    value = float(np.clip((v[mask] * w[mask]).sum() / total, -5.0, 5.0))
    return IndexResult(round(value, 4), total, int(mask.sum()), "ok")


def news_index(events: pd.DataFrame) -> IndexResult:
    if events.empty:
        return IndexResult(None, 0.0, 0, "insufficient data")
    return weighted_index(events["impact"], events["effective_weight"])


def combined_index(events: pd.DataFrame, indicators: pd.DataFrame) -> IndexResult:
    ev_v = events["impact"].tolist() if not events.empty else []
    ev_w = events["effective_weight"].tolist() if not events.empty else []
    ind = indicators.dropna(subset=["impact_score"]) if not indicators.empty else indicators
    in_v = ind["impact_score"].tolist() if not ind.empty else []
    in_w = ind["effective_weight"].tolist() if not ind.empty else []
    res = weighted_index(ev_v + in_v, ev_w + in_w)
    news_w = float(np.nansum(ev_w)) if ev_w else 0.0
    ext_w = float(np.nansum(in_w)) if in_w else 0.0
    res.components = {
        "news_sum": float(np.nansum(np.array(ev_v) * np.array(ev_w))) if ev_w else 0.0,
        "news_weight": news_w,
        "external_sum": float(np.nansum(np.array(in_v) * np.array(in_w))) if in_w else 0.0,
        "external_weight": ext_w,
        "news_share": news_w / (news_w + ext_w) if (news_w + ext_w) > 0 else np.nan,
    }
    return res


def category_breakdown(events: pd.DataFrame) -> pd.DataFrame:
    """Per category: signed sub-index, risk intensity and contribution to the news index.

    contribution_c = Σ P_i D_i α_c R_ic W_i / Σ W_i  → Σ_c contribution_c = news index
    intensity_c    = Σ R_ic W_i / Σ W_i                (0..5, unsigned)
    """
    rows = []
    w = events["effective_weight"] if not events.empty else pd.Series(dtype=float)
    total = float(w.sum()) if len(w) else 0.0
    for c in config.CATEGORIES:
        if total <= MIN_EVIDENCE:
            rows.append({"category": c, "label": config.CATEGORY_LABELS[c], "intensity": np.nan,
                         "signed_index": np.nan, "contribution": np.nan,
                         "n_events": 0, "n_negative": 0, "n_positive": 0})
            continue
        r = events[f"risk_{c}"]
        signed = events["direction"] * events["direct_coefficient"] * r
        has = (r > 0) & (w > 0)
        rows.append({
            "category": c, "label": config.CATEGORY_LABELS[c],
            "intensity": float((r * w).sum() / total),
            "signed_index": float((signed * w)[has].sum() / w[has].sum()) if w[has].sum() > 0 else np.nan,
            "contribution": float((signed * config.CATEGORY_WEIGHTS[c] * w).sum() / total),
            "n_events": int(has.sum()),
            "n_negative": int((has & (events["direction"] < 0)).sum()),
            "n_positive": int((has & (events["direction"] > 0)).sum()),
        })
    return pd.DataFrame(rows)


def category_indices(events: pd.DataFrame, indicators: pd.DataFrame) -> pd.DataFrame:
    """Индексы пяти направлений (−5…+5).

    I_c = [Σ_i P_i·D_i·R_ic·W_i + Σ_{k∈c} E_k·W_ext,k] / [Σ_{i: R_ic>0} W_i + Σ_{k∈c} W_ext,k]
    Показатели относятся к направлению по config.INDICATORS[k]["category"].
    """
    rows = []
    ind = indicators.dropna(subset=["impact_score"]) if not indicators.empty else indicators
    for c in config.CATEGORIES:
        num = den = 0.0
        n_ev = n_ind = 0
        if not events.empty:
            has = (events[f"risk_{c}"] > 0) & (events["effective_weight"] > 0)
            e = events[has]
            num += float((e["direction"] * e["direct_coefficient"] * e[f"risk_{c}"] * e["effective_weight"]).sum())
            den += float(e["effective_weight"].sum())
            n_ev = int(has.sum())
        if not ind.empty:
            k = ind[ind["indicator_id"].map(lambda x: config.INDICATORS[x].get("category")) == c]
            num += float((k["impact_score"] * k["effective_weight"]).sum())
            den += float(k["effective_weight"].sum())
            n_ind = int(len(k))
        val = float(np.clip(num / den, -5, 5)) if den > MIN_EVIDENCE else None
        rows.append({"category": c, "label": config.CATEGORY_LABELS[c], "index_value": val,
                     "n_events": n_ev, "n_indicators": n_ind, "evidence": den})
    return pd.DataFrame(rows)


def interpret(value: float | None) -> tuple[str, str]:
    """Status label and colour key for an index value."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "Недостаточно данных", "neutral"
    if value <= -3:
        return "Критически неблагоприятная", "negative"
    if value <= -1.5:
        return "Неблагоприятная", "negative"
    if value < -0.5:
        return "Умеренно неблагоприятная", "negative"
    if value <= 0.5:
        return "Нейтральная", "neutral"
    if value < 1.5:
        return "Умеренно благоприятная", "positive"
    if value < 3:
        return "Благоприятная", "positive"
    return "Очень благоприятная", "positive"
