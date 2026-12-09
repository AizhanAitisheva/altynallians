"""Функции MVP по ТЗ: направления, законы, соцсети, природа, обратная связь, настройки, доставка."""
import numpy as np
import pandas as pd
import pytest

import config


def test_direction_decomposition_sums_to_daily_change(pipeline_db):
    from analytics.snapshot import compute_snapshot, load_run, movement_by_category

    db, res = pipeline_db
    data = load_run(db_path=db)
    end = pd.Timestamp(res["reference_date"])
    snap = compute_snapshot(data, end - pd.Timedelta(days=29), end)
    mv = movement_by_category(snap)
    assert set(mv["category"]) == set(config.CATEGORIES)
    assert mv["delta"].sum() == pytest.approx(snap.combined.value - snap.previous_value, abs=2e-4)
    ci = snap.category_index
    assert ci["index_value"].dropna().between(-5, 5).all()
    assert ci.set_index("category").at["economic", "n_indicators"] == 4   # золото, курс, дизель, тариф


def test_category_index_manual():
    from analytics.impact_index import category_indices

    ev = pd.DataFrame({"direction": [-1, 1], "direct_coefficient": [1.0, 0.5], "effective_weight": [0.5, 0.5],
                       **{f"risk_{c}": [0, 0] for c in config.CATEGORIES}})
    ev["risk_economic"] = [4, 2]
    ind = pd.DataFrame({"indicator_id": ["gold_price"], "impact_score": [3.0], "effective_weight": [1.0]})
    out = category_indices(ev, ind).set_index("category")
    assert out.at["economic", "index_value"] == pytest.approx((-1 * 4 * 0.5 + 1 * 0.5 * 2 * 0.5 + 3.0) / 2.0)
    assert pd.isna(out.at["social", "index_value"])


def test_legislation_stages_and_deadline():
    from analytics.legislation import build_tracker, detect_stage, effective_date

    assert detect_stage("Президент подписал закон о повышении ставки роялти") == "signed"
    assert detect_stage("Parliament adopts law raising royalty rate in third reading") == "adopted"
    assert detect_stage("Министерство опровергло слухи") == "denied"
    assert effective_date("Закон вступает в силу с 1 января", "2026-11-29") == "01.01.2027"
    ev = pd.DataFrame([
        {"title": "Кабинет министров одобрил законопроект о повышении ставки роялти", "text": "с 1 января",
         "published_at": pd.Timestamp("2026-10-22"), "impact": -1.0, "direction": -1, "url": "u1",
         "reliability_status": "verified", "event_id": "a"},
        {"title": "Президент подписал закон о повышении ставки роялти", "text": "", "published_at": pd.Timestamp("2026-11-29"),
         "impact": -1.6, "direction": -1, "url": "u2", "reliability_status": "verified", "event_id": "b"}])
    t = build_tracker(ev).iloc[0]
    assert t["stage"] == "signed" and t["probability"] == 1.0 and t["deadline"] == "01.01.2027" and t["n_news"] == 2


def test_social_tone_topic_and_corridor():
    from analytics.social import classify_post, daily_stats

    assert classify_post("Требуем, чтобы рудник брал на работу местных") == (-1, "трудоустройство")
    assert classify_post("Рудник построил спортзал для школы, спасибо")[0] == 1
    days = pd.date_range("2026-01-01", periods=40)
    counts = [5] * 39 + [30]
    posts = pd.DataFrame([{"post_id": f"{d}-{i}", "published_at": d, "tone": -1 if i == 0 else 0}
                          for d, n in zip(days, counts) for i in range(n)])
    st = daily_stats(posts, baseline_days=28, sigma=2.0)
    assert bool(st.iloc[-1]["spike"]) and not st.iloc[:-1]["spike"].any()


def test_nature_lost_days():
    from analytics.nature import day_risks, expected_lost_days

    fc = pd.DataFrame({"forecast_date": pd.date_range("2026-12-09", periods=3), "t_max": [-5, -5, 2],
                       "t_min": [-10, -35, -3], "precip_mm": [0, 0, 30], "snow_cm": [25, 0, 0], "wind_ms": [1, 1, 1]})
    r = day_risks(fc, road_open_pct=50)
    assert list(r["loss_probability"]) == [0.8, 0.5, 0.5]       # дорога 0,8 > снег 0,7; мороз; осадки
    assert expected_lost_days(r) == pytest.approx(1.8)
    assert r.iloc[0]["avalanche"] == "средняя"


def test_feedback_record_and_quality(pipeline_db):
    from analytics import feedback as F

    db, _ = pipeline_db
    assert F.predicted_usefulness(0, 0.9, 3) == 0
    assert 1 <= F.predicted_usefulness(1, 0.1, 0.1) <= F.predicted_usefulness(1, 1.0, 3.0) == 5
    F.record("DEMO-046", "finance", 5, user="test", model_score=4, created_at="2026-12-08", db_path=db)
    fb = F.load(db_path=db)
    assert (fb["source"] == "user").sum() == 1 and (fb["source"] == "demo").sum() > 0
    with pytest.raises(ValueError):
        F.record("x", "finance", 7, db_path=db)
    q = F.weekly_quality(pd.DataFrame({"week_start": [1, 1, 1, 1], "useful": [1, 1, 0, 0],
                                       "pred_useful": [1, 0, 0, 1], "model_score": [4, 1, 1, 4]}))
    assert q.iloc[0]["f1"] == pytest.approx(0.5)


def test_settings_file_overrides(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text('["веса_направлений"]\n"экономика" = 2\n"политика" = 1\n"социум" = 1\n"технологии" = 0\n"природа" = 0\n'
                 '["пороги"]\n"важное_событие" = 2.5\n', encoding="utf-8")
    saved = (dict(config.CATEGORY_WEIGHTS), config.ATTENTION_THRESHOLD)
    try:
        config.apply_settings(p)
        assert config.CATEGORY_WEIGHTS["economic"] == pytest.approx(0.5)
        assert sum(config.CATEGORY_WEIGHTS.values()) == pytest.approx(1.0)
        assert config.ATTENTION_THRESHOLD == 2.5
    finally:
        config.CATEGORY_WEIGHTS, config.ATTENTION_THRESHOLD = saved


def test_digest_has_rating_links_and_telegram_preview(pipeline_db, tmp_path, monkeypatch):
    from analytics.snapshot import compute_snapshot, load_run
    from digest.digest_generator import build_digest, render_html
    from notifications import telegram_service

    db, res = pipeline_db
    data = load_run(db_path=db)
    end = pd.Timestamp(res["reference_date"])
    d = build_digest(compute_snapshot(data, end - pd.Timedelta(days=29), end), data, "finance")
    html = render_html(d)
    assert "?rate=" in html and "score=5" in html and "ДЕМО-ДАННЫЕ" in html
    monkeypatch.setattr(config, "OUTBOX_DIR", tmp_path)
    out = telegram_service.send(telegram_service.digest_text(d), test_mode=True, db_path=db)
    assert out["status"] == "preview" and list(tmp_path.glob("*.txt"))
