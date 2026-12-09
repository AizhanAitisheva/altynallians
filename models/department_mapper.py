"""Event → department mapping with a relevance coefficient M_ij in [0, 1].

M_ij = clip(0.65 × K_ij + 0.35 × A_ij, 0, 1)
  K_ij  keyword evidence: strongest matched department keyword weight
        + 0.15 for every additional matched keyword (max 1)
  A_ij  category affinity: Σ_c affinity_jc × R_ic / Σ_c R_ic, scaled by
        min(1, max_c R_ic / 3) so that weak events transfer less
Company Management additionally receives max(M, magnitude / 5) because senior
management should see every event with a large potential effect.
Departments with M_ij < DEPARTMENT_THRESHOLD are not considered affected.
Each coefficient carries a human-readable explanation.
"""
from __future__ import annotations

from dataclasses import dataclass

import config
from models.lexicon import find_terms


@dataclass
class DepartmentImpact:
    department_id: str
    coefficient: float
    explanation: str


def map_departments(text_norm: str, risk_scores: dict[str, float], magnitude: float,
                    departments: dict | None = None) -> list[DepartmentImpact]:
    depts = departments or config.DEPARTMENTS
    total_r = sum(risk_scores.values())
    if total_r <= 0:
        return []
    max_r = max(risk_scores.values())
    out: list[DepartmentImpact] = []
    for dep_id, dep in depts.items():
        kws = find_terms(text_norm, dep["keywords"])
        k = 0.0
        if kws:
            k = min(1.0, max(dep["keywords"][t] for t in kws) + 0.15 * (len(kws) - 1))
        aff = sum(dep["affinity"][c] * risk_scores[c] for c in config.CATEGORIES) / total_r
        aff *= min(1.0, max_r / 3.0)
        m = min(1.0, 0.65 * k + 0.35 * aff)
        reasons = []
        if kws:
            reasons.append("упоминается: " + ", ".join(t.strip() for t in kws[:5]))
        top_cats = [c for c in config.CATEGORIES if risk_scores[c] > 0 and dep["affinity"][c] >= 0.5]
        if top_cats:
            reasons.append("затрагивает сферы: " + ", ".join(
                f"{config.CATEGORY_LABELS[c]} ({risk_scores[c]:.0f} из 5)" for c in top_cats))
        if dep_id == "management" and magnitude / 5 > m:
            m = magnitude / 5
            reasons.append(f"сила события {magnitude:.1f} из 5 — важно для руководства")
        m = round(m, 3)
        if m >= config.DEPARTMENT_THRESHOLD:
            out.append(DepartmentImpact(dep_id, m, "; ".join(reasons) or "по профилю отдела"))
    return sorted(out, key=lambda d: -d.coefficient)
