"""News weight  W_i = Q_i × V_i × U_i × T_i   (section 8.3)

Q_i source reliability · V_i business significance · U_i novelty ·
T_i = 2^(-t_i / H) temporal decay, H depending on the event horizon.

Anti-double-counting adjustments (applied on top of W_i, shown separately):
  * duplicate cap: within one event cluster (and direction) the weights are rescaled so that
    the cluster weighs exactly as much as its strongest single report
    (s = max_W / Σ_W). Repeating a story therefore never moves the index.
  * overlap discount: a news item describing a change that is already
    measured by an external indicator in the index keeps OVERLAP_DISCOUNT of
    its weight.
W_eff_i = W_i × s_cluster × overlap_i
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

import config
from models.lexicon import HORIZON_TERMS, SCOPE_TERMS, find_terms


def temporal_decay(days_since: float, half_life: float) -> float:
    if half_life <= 0:
        raise ValueError("half-life must be positive")
    if days_since < 0:  # event in the future relative to the as-of date
        return 0.0
    return float(2.0 ** (-days_since / half_life))


def detect_horizon(text_norm: str) -> str:
    for horizon in ("regulatory", "weather", "market", "technology", "social"):
        if find_terms(text_norm, HORIZON_TERMS[horizon]):
            return horizon
    return "ordinary"


def detect_scope(text_norm: str) -> str:
    for scope in ("company", "talas", "national", "regional", "global"):
        if find_terms(text_norm, SCOPE_TERMS[scope]):
            return scope
    return "industry"


def business_significance(n_departments: int, scope: str, max_risk: float) -> tuple[float, str]:
    """V_i from the breadth of the effect (number of affected departments, scope)."""
    lv = config.SIGNIFICANCE_LEVELS
    if n_departments >= 6 or (max_risk >= 5 and scope in ("company", "talas")):
        return lv["company_wide"], "company_wide"
    if n_departments >= 2:
        if scope in ("global", "industry", "regional") and n_departments < 4:
            return lv["industry"], "industry"
        return lv["several_departments"], "several_departments"
    if n_departments == 1:
        return lv["one_department"], "one_department"
    if scope in ("global", "industry", "regional"):
        return lv["industry"], "industry"
    return lv["indirect"], "indirect"


def news_weight(q: float, v: float, u: float, t: float) -> float:
    for name, x in (("Q", q), ("V", v), ("U", u), ("T", t)):
        if not 0 <= x <= 1:
            raise ValueError(f"{name} must be within [0, 1], got {x}")
    return q * v * u * t


def apply_weights(events: pd.DataFrame, as_of: date | pd.Timestamp,
                  overlap_indicators: set[str] | None = None) -> pd.DataFrame:
    """Recompute T, W and the anti-double-counting adjustments for an as-of date.

    events needs: published_at, source_reliability, significance, novelty,
    half_life, cluster_id, linked_indicator, impact, relevant.
    """
    df = events.copy()
    as_of = pd.Timestamp(as_of)
    pub = pd.to_datetime(df["published_at"])
    age = (as_of - pub).dt.days.astype(float)
    in_window = (age >= 0) & (age <= config.NEWS_LOOKBACK_DAYS) & (df["relevant"].astype(int) == 1)
    df["age_days"] = age
    df["temporal_decay"] = [temporal_decay(a, h) if ok else 0.0
                            for a, h, ok in zip(age, df["half_life"], in_window)]
    df["weight"] = df["source_reliability"] * df["significance"] * df["novelty"] * df["temporal_decay"]
    # reports pointing in the same direction about one event are capped together;
    # a follow-up that reverses the event (e.g. "road reopened") is kept separately
    keys = [df["cluster_id"], df["direction"]]
    cluster_sum = df.groupby(keys)["weight"].transform("sum")
    cluster_max = df.groupby(keys)["weight"].transform("max")
    df["dedup_factor"] = np.where(cluster_sum > 0, cluster_max / cluster_sum.replace(0, np.nan), 1.0)
    df["dedup_factor"] = df["dedup_factor"].fillna(1.0)
    overlap_indicators = overlap_indicators or set()
    linked = df["linked_indicator"].fillna("")
    df["overlap_factor"] = np.where(linked.isin(overlap_indicators) & (linked != ""), config.OVERLAP_DISCOUNT, 1.0)
    df["effective_weight"] = df["weight"] * df["dedup_factor"] * df["overlap_factor"]
    df["contribution"] = df["impact"] * df["effective_weight"]
    return df
