"""Event scoring, weights, decay, reliability and NLP behaviour."""
import numpy as np
import pandas as pd
import pytest

import config
from analytics.event_scoring import compute_event_impact, validate_weights
from analytics.news_weighting import news_weight, temporal_decay
from analytics.pipeline import analyze_news
from analytics.reliability import reliability_score
from models.sentiment import classify_direction
from processing.cleaner import normalize_for_matching
from processing.relevance import classify_relevance

W = {"economic": 0.30, "political": 0.20, "social": 0.15, "technological": 0.20, "natural": 0.15}


def test_category_weights_sum_to_one():
    assert abs(sum(config.CATEGORY_WEIGHTS.values()) - 1.0) < 1e-12
    validate_weights(config.CATEGORY_WEIGHTS)
    with pytest.raises(ValueError):
        validate_weights({**W, "economic": 0.5})


def test_manual_event_impact_example():
    """Manual calculation from the championship brief.

    I = −1 × 0.9 × (0.30·1 + 0.20·0 + 0.15·2 + 0.20·3 + 0.15·5)
      = −1 × 0.9 × (0.30 + 0 + 0.30 + 0.60 + 0.75) = −1 × 0.9 × 1.95 = −1.755

    NOTE: the brief states −2.07, which is an arithmetic slip in the brief
    (−2.07 would require Σα·R = 2.30). The formula itself is implemented exactly
    as specified; this test pins the arithmetically correct value.
    """
    s = compute_event_impact(-1, 0.9, {"economic": 1, "political": 0, "social": 2, "technological": 3, "natural": 5}, W)
    assert s.weighted_risk == pytest.approx(0.30 * 1 + 0.20 * 0 + 0.15 * 2 + 0.20 * 3 + 0.15 * 5)
    assert s.weighted_risk == pytest.approx(1.95)
    assert s.impact == pytest.approx(-1.755, abs=1e-9)
    assert s.magnitude == pytest.approx(1.755)


def test_brief_figure_reproduced_with_its_implied_sum():
    """−2.07 is obtained when Σα·R = 2.30, e.g. political = 1 and social = 3."""
    s = compute_event_impact(-1, 0.9, {"economic": 1, "political": 1, "social": 3, "technological": 3, "natural": 5}, W)
    assert s.impact == pytest.approx(-2.07, abs=1e-9)


def test_event_impact_bounds_random():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        r = {c: float(rng.integers(0, 6)) for c in config.CATEGORIES}
        s = compute_event_impact(int(rng.choice([-1, 0, 1])), float(rng.random()), r)
        assert -5 <= s.impact <= 5
    assert compute_event_impact(1, 1.0, {c: 5 for c in config.CATEGORIES}).impact == pytest.approx(5.0)
    assert compute_event_impact(-1, 1.0, {c: 5 for c in config.CATEGORIES}).impact == pytest.approx(-5.0)


def test_neutral_direction_gives_zero_impact_but_keeps_magnitude():
    s = compute_event_impact(0, 0.9, {"economic": 0, "political": 0, "social": 0, "technological": 0, "natural": 4})
    assert s.impact == 0 and s.magnitude == pytest.approx(0.9 * 0.15 * 4)


def test_news_weight_within_unit_interval():
    rng = np.random.default_rng(1)
    for _ in range(1000):
        w = news_weight(*rng.random(4))
        assert 0 <= w <= 1
    with pytest.raises(ValueError):
        news_weight(1.2, 1, 1, 1)


def test_temporal_decay():
    assert temporal_decay(0, 3) == 1.0
    assert temporal_decay(3, 3) == pytest.approx(0.5)
    assert temporal_decay(6, 3) == pytest.approx(0.25)
    assert temporal_decay(30, 30) == pytest.approx(temporal_decay(3, 3))  # regulatory decays slower
    assert temporal_decay(-1, 3) == 0.0
    with pytest.raises(ValueError):
        temporal_decay(1, 0)


def test_reliability_score_formula():
    assert reliability_score(1.0, 0.5, 0.8) == pytest.approx(0.5 + 0.15 + 0.16)
    assert reliability_score(0.2, 0, 0) == pytest.approx(0.1)


def test_irrelevant_news_gets_zero_everything():
    raw = pd.DataFrame([{"news_id": "T1", "title": "Kyrgyz boxer wins gold medal at Asian championship",
                         "text": "The boxer won the gold medal in the 69 kg category.", "source_id": "demo_wire",
                         "url": "u", "published_at": "2026-12-01"}])
    ev, dep = analyze_news(raw)
    e = ev.iloc[0]
    assert e["relevant"] == 0 and e["impact"] == 0 and e["magnitude"] == 0
    assert all(e[f"risk_{c}"] == 0 for c in config.CATEGORIES)
    assert dep.empty


def test_generic_keyword_alone_is_not_relevant():
    assert not classify_relevance("New road opens in a mall parking lot", "").relevant
    assert classify_relevance("Gold price hits record", "Spot gold rose as central banks bought bullion").relevant


@pytest.mark.parametrize("text,expected", [
    ("gold prices rose to a record high", 1),
    ("cabinet approves increase of electricity tariffs for industrial consumers", -1),
    ("average salaries in mining sector up 18% as wages rose", -1),       # sounds positive, is a cost
    ("министерство опровергло слухи об отзыве лицензий", 1),               # denial of a negative rumour
    ("the national bank kept the policy rate unchanged; inflation in line with forecast", 0),
])
def test_direction_is_company_perspective(text, expected):
    assert classify_direction(normalize_for_matching(text)).direction == expected


def test_same_input_same_output():
    raw = pd.read_csv(config.SAMPLE_NEWS).head(12)
    a, _ = analyze_news(raw)
    b, _ = analyze_news(raw)
    pd.testing.assert_series_equal(a["impact"], b["impact"])
    pd.testing.assert_series_equal(a["cluster_id"], b["cluster_id"])
