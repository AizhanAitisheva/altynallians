"""Company index, duplicates, external normalisation and dashboard consistency."""
import math

import numpy as np
import pandas as pd
import pytest

import config
from analytics.external_scoring import impact_from_z, score_indicators, standardize
from analytics.impact_index import combined_index, news_index, weighted_index
from analytics.news_weighting import apply_weights
from tests.conftest import make_events


def test_weighted_index_manual():
    # (−2.07·0.8 + 1.5·0.4 + 0.6·0.2) / (0.8 + 0.4 + 0.2) = −0.936 / 1.4
    r = weighted_index([-2.07, 1.5, 0.6], [0.8, 0.4, 0.2])
    assert r.value == pytest.approx(round(-0.936 / 1.4, 4))
    assert r.total_weight == pytest.approx(1.4) and r.n_items == 3


def test_combined_index_manual():
    ev = pd.DataFrame({"impact": [-2.0, 1.0], "effective_weight": [0.5, 0.5]})
    ind = pd.DataFrame({"impact_score": [3.0, np.nan], "effective_weight": [1.0, 0.4]})
    r = combined_index(ev, ind)
    assert r.value == pytest.approx((-1.0 + 0.5 + 3.0) / 2.0)
    assert r.components["news_weight"] == pytest.approx(1.0)
    assert r.components["external_weight"] == pytest.approx(1.0)  # NaN indicator excluded


def test_missing_data_returns_status_not_zero():
    assert weighted_index([], []).value is None
    assert weighted_index([1.0, -2.0], [0.0, 0.0]).status == "insufficient data"
    assert news_index(pd.DataFrame(columns=["impact", "effective_weight"])).value is None


def test_index_bounds():
    r = weighted_index([5, 5, -5], [1, 1, 0.001])
    assert -5 <= r.value <= 5


def test_duplicates_do_not_change_index():
    asof = "2026-12-08"
    base = make_events([
        {"event_id": "a", "published_at": "2026-12-07", "impact": -2.0, "cluster_id": "C1"},
        {"event_id": "b", "published_at": "2026-12-06", "impact": 1.0, "cluster_id": "C2", "direction": 1},
    ])
    dup = pd.concat([base, make_events([{"event_id": "a2", "published_at": "2026-12-07", "impact": -2.0,
                                         "cluster_id": "C1", "novelty": 0.2}])], ignore_index=True)
    many = pd.concat([dup] + [make_events([{"event_id": f"a{i}", "published_at": "2026-12-07", "impact": -2.0,
                                            "cluster_id": "C1", "novelty": 0.2}]) for i in range(3, 10)],
                     ignore_index=True)
    i0 = news_index(apply_weights(base, asof)).value
    assert news_index(apply_weights(dup, asof)).value == pytest.approx(i0)
    assert news_index(apply_weights(many, asof)).value == pytest.approx(i0)


def test_overlap_with_indicator_is_discounted():
    ev = make_events([{"event_id": "g", "published_at": "2026-12-08", "impact": 1.0, "cluster_id": "G",
                       "linked_indicator": "gold_price", "direction": 1}])
    w_free = apply_weights(ev, "2026-12-08", set())["effective_weight"].iloc[0]
    w_over = apply_weights(ev, "2026-12-08", {"gold_price"})["effective_weight"].iloc[0]
    assert w_over == pytest.approx(w_free * config.OVERLAP_DISCOUNT)


def test_external_normalisation():
    assert standardize(12, 10, 1) == pytest.approx(2.0)
    assert standardize(100, 10, 1) == config.Z_CLIP            # outlier winsorised
    assert standardize(10, 10, 0) == 0.0                          # no variation
    assert impact_from_z(2.0, 1) == pytest.approx(5 * math.tanh(1.0))
    assert impact_from_z(2.0, -1) == pytest.approx(-5 * math.tanh(1.0))
    assert impact_from_z(-2.0, "two_sided") == pytest.approx(-5 * math.tanh(1.0))
    assert -5 < impact_from_z(1e6 if False else config.Z_CLIP, 1) < 5


def test_score_indicators_baseline_and_missing():
    days = pd.date_range("2026-01-01", periods=200, freq="D")
    vals = np.r_[np.full(199, 100.0) + np.tile([-1, 1], 100)[:199], 102.0]
    hist = pd.DataFrame({"indicator_id": "gold_price", "obs_date": days, "value": vals, "data_status": "demo",
                         "source": "test"})
    spec = {"gold_price": config.INDICATORS["gold_price"], "diesel_price": config.INDICATORS["diesel_price"]}
    out = score_indicators(hist, days[-1], indicators=spec).set_index("indicator_id")
    b = pd.Series(vals[:-1], index=days[:-1])
    b = b[b.index >= days[-1] - pd.Timedelta(days=180)]
    assert out.at["gold_price", "z_score"] == pytest.approx((102 - b.mean()) / b.std(ddof=1))
    assert out.at["gold_price", "impact_score"] > 0
    assert out.at["diesel_price", "data_status"] == "missing"
    assert out.at["diesel_price", "effective_weight"] == 0


def test_exposure_direction_differs_by_department():
    from analytics.external_scoring import direction_value

    spec = config.INDICATORS["usd_kgs"]
    assert direction_value(spec) == pytest.approx(sum(spec["exposure"].values()))
    assert direction_value(spec, "finance") > 0 > direction_value(spec, "procurement")


def test_pipeline_outputs(pipeline_db):
    from database.db import read_df

    db, res = pipeline_db
    assert res["n_news"] >= 50
    ev = read_df("SELECT * FROM analyzed_events", db_path=db)
    rs = read_df("SELECT * FROM risk_scores", db_path=db)
    assert set(rs["category"]) == set(config.CATEGORIES)
    assert ev["impact"].between(-5, 5).all()
    assert (ev.loc[ev["relevant"] == 0, "impact"] == 0).all()
    assert read_df("SELECT COUNT(*) n FROM departments", db_path=db)["n"].iloc[0] == len(config.DEPARTMENTS)
    hist = read_df("SELECT * FROM company_index_history", db_path=db)
    assert len(hist) == config.HISTORY_DAYS and hist["combined_index"].between(-5, 5).all()


def test_dashboard_uses_calculated_values(pipeline_db):
    """The snapshot used by every page reproduces the stored engine result, and the
    Executive Overview renders that exact number."""
    from streamlit.testing.v1 import AppTest

    from analytics.snapshot import compute_snapshot, load_run

    db, res = pipeline_db
    data = load_run(db_path=db)
    end = pd.Timestamp(res["reference_date"])
    snap = compute_snapshot(data, end - pd.Timedelta(days=config.HISTORY_DAYS - 1), end)
    stored = data.company_history["combined_index"].iloc[-1]
    assert snap.combined.value == pytest.approx(stored, abs=1e-4)

    at = AppTest.from_file(str(config.BASE_DIR / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception
    hero = [m.value for m in at.markdown if "kpi hero" in m.value]
    from utils.labels import ru_num

    default_view = compute_snapshot(data, end - pd.Timedelta(days=29), end)   # по умолчанию на главной — 30 дней
    assert hero and ru_num(default_view.combined.value) in hero[0]
