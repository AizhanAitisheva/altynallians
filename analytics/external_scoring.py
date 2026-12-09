"""External indicator normalisation and impact   (section 8.6)

Z_k = (X_k − μ_k) / σ_k       baseline = trailing window, or for seasonal
                               variables the same calendar window (±15 days)
                               of previous years
E_k = 5 × tanh(d_k × Z_k / 2)  ∈ (−5, 5)

Direction d_k:
  +1 / −1      higher is better / worse
  two_sided    any deviation from normal is adverse: E = −5 tanh(|Z| / 2)
  exposure     d = Σ business exposure coefficients (USD/KGS); a department
               may have its own exposure (Finance vs Procurement).
Outliers: Z is winsorised to ±Z_CLIP. Missing values: the indicator gets
status "missing" and weight 0 (it is not replaced by a neutral value).
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

import config

STATUS_QUALITY = {"live": 1.0, "historical": 0.8, "demo": 1.0, "missing": 0.0}


def standardize(x: float, mean: float, std: float, clip: float = config.Z_CLIP) -> float:
    if std is None or not np.isfinite(std) or std <= 1e-12:
        if mean is None or not np.isfinite(mean) or abs(x - mean) <= 1e-12:
            return 0.0
        return float(math.copysign(clip, x - mean))
    return float(max(-clip, min(clip, (x - mean) / std)))


def direction_value(spec: dict, department: str | None = None) -> float | str:
    d = spec["direction"]
    if d == "exposure":
        if department and department in spec.get("department_exposure", {}):
            return float(spec["department_exposure"][department])
        return float(sum(spec["exposure"].values()))
    return d


def impact_from_z(z: float, direction: float | str) -> float:
    if direction == "two_sided":
        return float(-5.0 * math.tanh(abs(z) / 2.0))
    return float(5.0 * math.tanh(float(direction) * z / 2.0))


def _baseline(series: pd.Series, as_of: pd.Timestamp, spec: dict) -> pd.Series:
    hist = series[series.index < as_of].dropna()
    if spec.get("seasonal"):
        doy = as_of.dayofyear
        mask = (hist.index <= as_of - pd.Timedelta(days=300))
        diff = np.abs(((hist.index.dayofyear - doy) + 182) % 365 - 182)
        seasonal = hist[mask & (diff <= config.SEASONAL_WINDOW_DAYS)]
        if len(seasonal) >= config.MIN_HISTORY_POINTS:
            return seasonal
        # fall back to a trailing window when there is no earlier season
    return hist[hist.index >= as_of - pd.Timedelta(days=spec["baseline_days"])]


def score_indicators(history: pd.DataFrame, as_of: date | pd.Timestamp,
                     department: str | None = None, indicators: dict | None = None) -> pd.DataFrame:
    """history columns: indicator_id, obs_date, value, data_status, source."""
    specs = indicators or config.INDICATORS
    as_of = pd.Timestamp(as_of)
    rows = []
    for key, spec in specs.items():
        h = history[history["indicator_id"] == key].copy()
        h["obs_date"] = pd.to_datetime(h["obs_date"])
        h = h.sort_values("obs_date").set_index("obs_date")
        upto = h[h.index <= as_of]
        base = dict(indicator_id=key, name=spec["label"], unit=spec["unit"], weight=spec["weight"],
                    direction=str(spec["direction"]), topic=spec["topic"])
        if upto.empty or pd.isna(upto["value"].iloc[-1]):
            rows.append({**base, "value": np.nan, "previous_value": np.nan, "obs_date": pd.NaT,
                         "baseline_mean": np.nan, "baseline_std": np.nan, "z_score": np.nan,
                         "impact_score": np.nan, "effective_weight": 0.0, "data_status": "missing",
                         "source": "", "quality_note": "no observation available", "pct_change_1d": np.nan,
                         "pct_change_30d": np.nan, "abs_change_30d": np.nan})
            continue
        current_date = upto.index[-1]
        value = float(upto["value"].iloc[-1])
        status = str(upto["data_status"].iloc[-1])
        stale_days = (as_of - current_date).days
        if status == "live" and stale_days > 3:
            status = "historical"
        prev = float(upto["value"].iloc[-2]) if len(upto) > 1 else np.nan
        month_ago = upto[upto.index <= current_date - pd.Timedelta(days=30)]
        prev30 = float(month_ago["value"].iloc[-1]) if len(month_ago) else np.nan
        baseline = _baseline(upto["value"], current_date, spec)
        note = ""
        if len(baseline) < config.MIN_HISTORY_POINTS:
            z, e, w, note = np.nan, np.nan, 0.0, f"insufficient history ({len(baseline)} points)"
            mean = std = np.nan
        else:
            mean, std = float(baseline.mean()), float(baseline.std(ddof=1))
            raw_z = (value - mean) / std if std > 1e-12 else 0.0
            z = standardize(value, mean, std)
            if abs(raw_z) > config.Z_CLIP:
                note = f"outlier: Z={raw_z:.1f} winsorised to ±{config.Z_CLIP}"
            elif std <= 1e-12:
                note = "no variation in baseline period"
            e = impact_from_z(z, direction_value(spec, department))
            w = spec["weight"] * STATUS_QUALITY.get(status, 0.0)
        rows.append({**base, "value": value, "previous_value": prev, "obs_date": current_date,
                     "baseline_mean": mean, "baseline_std": std, "z_score": z, "impact_score": e,
                     "effective_weight": w, "data_status": status, "source": str(upto["source"].iloc[-1]),
                     "quality_note": note,
                     # percentage change is only meaningful for strictly positive quantities
                     "pct_change_1d": (value / prev - 1) * 100 if np.isfinite(prev) and prev > 0 and value >= 0 else np.nan,
                     "pct_change_30d": (value / prev30 - 1) * 100 if np.isfinite(prev30) and prev30 > 0 and value >= 0 else np.nan,
                     "abs_change_30d": value - prev30 if np.isfinite(prev30) else np.nan})
    return pd.DataFrame(rows)
