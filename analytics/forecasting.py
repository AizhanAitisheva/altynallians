"""Forecasting of the Corporate Impact Index   (section 10)

1. EWMA:       Î_(t+1) = λ I_t + (1 − λ) Î_t,  Î_1 = I_1
2. Regression: I_(t+1) = β0 + β1 G_t + β2 USD_t + β3 E_t + β4 W_t + β5 N_t + ε
               (OLS, features lagged by one day)
Validation uses a chronological train/test split (no shuffling) and reports
MAE / RMSE against a naive "tomorrow = today" baseline. Intervals are shown
only when there are at least 30 one-step errors, and are labelled approximate
(±1.96 × RMSE × √h, assuming roughly normal, independent errors).
With demo data, every forecast is labelled ILLUSTRATIVE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config


@dataclass
class ForecastResult:
    method: str
    status: str                       # ok / insufficient data
    label: str
    forecast: pd.DataFrame = field(default_factory=pd.DataFrame)  # date, value, lower, upper
    metrics: dict = field(default_factory=dict)
    fitted: pd.Series | None = None
    coefficients: dict = field(default_factory=dict)


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def chronological_split(n: int, train_share: float = config.TRAIN_SHARE) -> tuple[slice, slice]:
    cut = max(1, min(n - 1, int(round(n * train_share))))
    return slice(0, cut), slice(cut, n)


def ewma_series(values: np.ndarray, lam: float) -> np.ndarray:
    """One-step-ahead EWMA forecasts: out[t] is the forecast for values[t] made at t-1."""
    if not 0 < lam <= 1:
        raise ValueError("lambda must be in (0, 1]")
    f = np.empty(len(values))
    f[0] = values[0]
    for t in range(1, len(values)):
        f[t] = lam * values[t - 1] + (1 - lam) * f[t - 1]
    return f


def ewma_forecast(history: pd.Series, lam: float = config.EWMA_LAMBDA, horizon: int = 5,
                  label: str = "") -> ForecastResult:
    s = history.dropna().astype(float)
    if len(s) < config.FORECAST_MIN_POINTS:
        return ForecastResult("EWMA", "insufficient data",
                              f"Insufficient history: {len(s)} points (minimum {config.FORECAST_MIN_POINTS}).")
    v = s.to_numpy()
    f = ewma_series(v, lam)
    next_val = lam * v[-1] + (1 - lam) * f[-1]
    tr, te = chronological_split(len(v))
    err = v[1:] - f[1:]
    metrics = {"MAE_test": mae(v[te], f[te]), "RMSE_test": rmse(v[te], f[te]),
               "MAE_naive_test": mae(v[te], v[te.start - 1:te.stop - 1]),
               "RMSE_naive_test": rmse(v[te], v[te.start - 1:te.stop - 1]),
               "n_train": tr.stop, "n_test": te.stop - te.start}
    sigma = float(np.sqrt(np.mean(err ** 2))) if len(err) else np.nan
    dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    show_ci = len(err) >= 30
    rows = []
    for h, d in enumerate(dates, start=1):
        half = 1.96 * sigma * np.sqrt(h) if show_ci else np.nan
        rows.append({"date": d, "value": float(np.clip(next_val, -5, 5)),
                     "lower": float(np.clip(next_val - half, -5, 5)) if show_ci else np.nan,
                     "upper": float(np.clip(next_val + half, -5, 5)) if show_ci else np.nan})
    return ForecastResult("EWMA", "ok", label or "EWMA forecast", pd.DataFrame(rows), metrics,
                          pd.Series(f, index=s.index))


FEATURES = ["gold", "usd", "energy", "weather", "news"]


def regression_forecast(frame: pd.DataFrame, label: str = "") -> ForecastResult:
    """frame: daily index with columns combined_index + FEATURES, indexed by date."""
    import statsmodels.api as sm

    df = frame[["combined_index"] + FEATURES].astype(float).dropna()
    if len(df) < config.REGRESSION_MIN_POINTS:
        return ForecastResult("Regression", "insufficient data",
                              f"Insufficient history: {len(df)} points (minimum {config.REGRESSION_MIN_POINTS}).")
    X = df[FEATURES].shift(1)
    y = df["combined_index"]
    data = pd.concat([y, X], axis=1).dropna()
    tr, te = chronological_split(len(data))
    Xtr = sm.add_constant(data[FEATURES].iloc[tr], has_constant="add")
    Xte = sm.add_constant(data[FEATURES].iloc[te], has_constant="add")
    model = sm.OLS(data["combined_index"].iloc[tr], Xtr).fit()
    pred_te = model.predict(Xte)
    y_te = data["combined_index"].iloc[te].to_numpy()
    naive = data["combined_index"].shift(1).iloc[te].to_numpy()
    metrics = {"MAE_test": mae(y_te, pred_te), "RMSE_test": rmse(y_te, pred_te),
               "MAE_naive_test": mae(y_te, naive), "RMSE_naive_test": rmse(y_te, naive),
               "R2_train": float(model.rsquared), "n_train": tr.stop, "n_test": te.stop - te.start}
    # refit on all data for the next-day forecast
    full = sm.OLS(data["combined_index"], sm.add_constant(data[FEATURES], has_constant="add")).fit()
    x_last = sm.add_constant(df[FEATURES].iloc[[-1]], has_constant="add")
    pred = full.get_prediction(x_last).summary_frame(alpha=0.05)
    show_ci = (len(data) - len(FEATURES) - 1) >= 30
    nxt = df.index[-1] + pd.Timedelta(days=1)
    fc = pd.DataFrame([{"date": nxt, "value": float(np.clip(pred["mean"].iloc[0], -5, 5)),
                        "lower": float(np.clip(pred["obs_ci_lower"].iloc[0], -5, 5)) if show_ci else np.nan,
                        "upper": float(np.clip(pred["obs_ci_upper"].iloc[0], -5, 5)) if show_ci else np.nan}])
    coefs = {k: float(v) for k, v in full.params.items()}
    return ForecastResult("Regression", "ok", label or "OLS regression forecast", fc, metrics,
                          coefficients=coefs)
