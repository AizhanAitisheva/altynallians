"""Department mapping and department-specific indices."""
import pandas as pd
import pytest

import config
from analytics.department_index import department_indices
from analytics.pipeline import analyze_news
from models.department_mapper import map_departments
from models.risk_classifier import classify_risk
from processing.cleaner import normalize_for_matching


def _map(text):
    norm = normalize_for_matching(text)
    risk = classify_risk(norm, True)
    return {d.department_id: d for d in map_departments(norm, risk.scores, 2.0)}


def test_departments_configured():
    # 18 подразделений из брифа чемпионата + юридический отдел из ТЗ MVP (пилотный)
    assert len(config.DEPARTMENTS) == 19
    assert set(config.PILOT_DEPARTMENTS) <= set(config.DEPARTMENTS)


def test_snowfall_example_from_brief():
    m = _map("Heavy snowfall causes temporary restrictions on mountain roads in Talas Region")
    for dep in ["mine", "procurement", "construction", "ohs", "camp"]:
        assert dep in m, dep
    assert all(0 <= d.coefficient <= 1 and d.explanation for d in m.values())


def test_coefficients_depend_on_event():
    snow = _map("Heavy snowfall causes temporary restrictions on mountain roads in Talas Region")
    tax = _map("Parliament adopts law raising royalty tax rate for gold mining companies")
    assert "finance" in tax and tax["finance"].coefficient > snow.get("finance", tax["finance"]).coefficient - 1e-9
    assert "procurement" in snow and snow["procurement"].coefficient > tax["procurement"].coefficient \
        if "procurement" in tax else "procurement" in snow
    assert len({round(d.coefficient, 3) for d in snow.values()}) > 1   # not identical coefficients


def test_department_indices_are_independent():
    ev = pd.DataFrame({"event_id": ["e1", "e2"], "impact": [-2.0, 1.0], "effective_weight": [0.5, 0.5]})
    dep = pd.DataFrame({"event_id": ["e1", "e2"], "department_id": ["finance", "hr"], "coefficient": [1.0, 0.8]})
    out = department_indices(ev, dep, None, include_indicators=False).set_index("department_id")
    assert out.at["finance", "index_value"] == pytest.approx(-2.0)
    assert out.at["hr", "index_value"] == pytest.approx(1.0)
    assert out.at["ecology", "index_value"] is None or pd.isna(out.at["ecology", "index_value"])
    assert out.at["ecology", "status"] == "insufficient data"
    ev2 = ev.assign(impact=[-4.0, 1.0])                       # change only the finance event
    out2 = department_indices(ev2, dep, None, include_indicators=False).set_index("department_id")
    assert out2.at["hr", "index_value"] == out.at["hr", "index_value"]
    assert out2.at["finance", "index_value"] == pytest.approx(-4.0)


def test_department_formula_weighted_by_m():
    ev = pd.DataFrame({"event_id": ["a", "b"], "impact": [-3.0, 2.0], "effective_weight": [0.4, 0.2]})
    dep = pd.DataFrame({"event_id": ["a", "b"], "department_id": ["energy", "energy"], "coefficient": [0.5, 1.0]})
    out = department_indices(ev, dep, None, include_indicators=False).set_index("department_id")
    expected = (-3 * 0.4 * 0.5 + 2 * 0.2 * 1.0) / (0.4 * 0.5 + 0.2 * 1.0)
    assert out.at["energy", "index_value"] == pytest.approx(expected)


def test_pipeline_mapping_on_demo_event():
    raw = pd.DataFrame([{"news_id": "X", "title": "Cabinet approves increase of industrial electricity tariffs by 20%",
                         "text": "Tariffs for mining companies rise from January 1.", "source_id": "demo_official",
                         "url": "u", "published_at": "2026-12-01"}])
    _, dep = analyze_news(raw)
    assert {"energy", "finance"} <= set(dep["department_id"])
