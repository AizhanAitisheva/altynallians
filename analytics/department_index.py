"""Department-specific indices   (section 8.8)

I_j = [Σ_i I_i W_i M_ij + Σ_k E_kj W_ext_k M_kj] / [Σ_i W_i M_ij + Σ_k W_ext_k M_kj]

M_ij  event→department relevance (department_mapper)
M_kj  indicator→department relevance (config.INDICATORS[k]["departments"])
E_kj  indicator impact using the department's own exposure where configured
      (e.g. a weaker som helps Finance but hurts Procurement).
Each department is computed only from its own evidence; a department without
evidence returns None ("insufficient data"), never a misleading 0.
"""
from __future__ import annotations

import pandas as pd

import config
from analytics.external_scoring import direction_value, impact_from_z
from analytics.impact_index import MIN_EVIDENCE

MIN_DEPARTMENT_EVIDENCE = 0.02


def department_indices(events: pd.DataFrame, dept_impacts: pd.DataFrame,
                       indicator_scores: pd.DataFrame | None = None,
                       include_indicators: bool = True) -> pd.DataFrame:
    """events: weighted events (event_id, impact, effective_weight, ...);
    dept_impacts: event_id, department_id, coefficient."""
    merged = dept_impacts.merge(events[["event_id", "impact", "effective_weight"]], on="event_id", how="inner")
    merged = merged[merged["effective_weight"] > 0]
    rows = []
    for dep_id, dep in config.DEPARTMENTS.items():
        sub = merged[merged["department_id"] == dep_id]
        num = float((sub["impact"] * sub["effective_weight"] * sub["coefficient"]).sum())
        den = float((sub["effective_weight"] * sub["coefficient"]).sum())
        news_den = den
        ext_parts = []
        if include_indicators and indicator_scores is not None and not indicator_scores.empty:
            for _, ind in indicator_scores.dropna(subset=["z_score"]).iterrows():
                spec = config.INDICATORS[ind["indicator_id"]]
                m = spec.get("departments", {}).get(dep_id, 0.0)
                if m <= 0 or ind["effective_weight"] <= 0:
                    continue
                e = impact_from_z(ind["z_score"], direction_value(spec, dep_id))
                num += e * ind["effective_weight"] * m
                den += ind["effective_weight"] * m
                ext_parts.append((ind["indicator_id"], e))
        value = round(max(-5.0, min(5.0, num / den)), 4) if den > MIN_EVIDENCE and den >= MIN_DEPARTMENT_EVIDENCE else None
        rows.append({"department_id": dep_id, "department": dep["name"], "index_value": value,
                     "evidence": den, "news_evidence": news_den, "n_events": int(len(sub)),
                     "n_indicators": len(ext_parts),
                     "status": "ok" if value is not None else "insufficient data"})
    return pd.DataFrame(rows)
