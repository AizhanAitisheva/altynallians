"""Forecasting: EWMA recursion, insufficient data, chronological validation."""
import numpy as np
import pandas as pd
import pytest

import config
from analytics.forecasting import (chronological_split, ewma_forecast, ewma_series, mae, regression_forecast,
                                   rmse)


def _series(n, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(np.clip(np.cumsum(rng.normal(0, 0.2, n)), -5, 5),
                     index=pd.date_range("2026-01-01", periods=n, freq="D"))


def test_ewma_recursion_manual():
    f = ewma_series(np.array([1.0, 2.0, 3.0]), 0.4)
    assert f[0] == 1.0
    assert f[1] == pytest.approx(0.4 * 1 + 0.6 * 1)
    assert f[2] == pytest.approx(0.4 * 2 + 0.6 * f[1])


def test_insufficient_history():
    r = ewma_forecast(_series(5))
    assert r.status == "insufficient data" and r.forecast.empty
    frame = pd.DataFrame({"combined_index": _series(10), "gold": 0.1, "usd": 0.1, "energy": 0.1,
                          "weather": 0.1, "news": 0.1})
    assert regression_forecast(frame).status == "insufficient data"


def test_ewma_ok_with_bounds_and_interval():
    r = ewma_forecast(_series(60), label="test")
    assert r.status == "ok" and len(r.forecast) == 5
    assert r.forecast["value"].between(-5, 5).all()
    assert r.forecast["lower"].notna().all()  # ≥ 30 errors → interval shown
    assert {"MAE_test", "RMSE_test", "MAE_naive_test"} <= set(r.metrics)
    assert ewma_forecast(_series(config.FORECAST_MIN_POINTS + 2)).forecast["lower"].isna().all()


def test_chronological_split_has_no_leakage():
    tr, te = chronological_split(50, 0.7)
    assert tr.stop == te.start and tr.stop == 35
    assert max(range(50)[tr]) < min(range(50)[te])


def test_regression_forecast_runs():
    s = _series(80, 3)
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"combined_index": s, "gold": rng.normal(size=80), "usd": rng.normal(size=80),
                          "energy": rng.normal(size=80), "weather": rng.normal(size=80), "news": s.shift(1).fillna(0)})
    r = regression_forecast(frame)
    assert r.status == "ok"
    assert r.metrics["n_train"] + r.metrics["n_test"] == 79
    assert -5 <= r.forecast["value"].iloc[0] <= 5


def test_error_metrics():
    assert mae([1, 2], [1, 4]) == 1.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))
