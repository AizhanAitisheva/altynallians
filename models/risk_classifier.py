"""Five independent risk-category scores (0-5) per relevant event.

R_c = round( min(5, Σ term weights + severity amplifier + proximity bonus) )
  * term weights: models.lexicon.CATEGORY_TERMS (each distinct term counted once)
  * severity amplifier: up to +2 for words such as "halted", "deficit",
    "third reading", applied only to categories that already have evidence
  * proximity bonus: +0.5 when Talas / Jeruy is explicitly mentioned
A relevant event with no category evidence gets 1 in its most likely category
(indirect influence), so that relevance and risk stay consistent.
Interpretation: 0 not relevant · 1-2 indirect · 3 noticeable · 4 serious · 5 critical.
"""
from __future__ import annotations

from dataclasses import dataclass

import config
from models.lexicon import CATEGORY_TERMS, PROXIMITY_TERMS, SEVERITY_TERMS, find_terms

TOPIC_TO_CATEGORY = {
    "mining": "economic", "gold_market": "economic", "regulation": "political", "energy": "technological",
    "equipment": "technological", "logistics": "technological", "natural": "natural", "labor": "social",
    "community": "social", "environment": "natural", "technology": "technological", "macro": "economic",
}


@dataclass
class RiskResult:
    scores: dict[str, float]
    terms: dict[str, list[str]]
    severity: float


def zero_scores() -> dict[str, float]:
    return {c: 0.0 for c in config.CATEGORIES}


def classify_risk(text_norm: str, relevant: bool, topics: list[str] | None = None) -> RiskResult:
    if not relevant:
        return RiskResult(zero_scores(), {c: [] for c in config.CATEGORIES}, 0.0)
    severity_terms = find_terms(text_norm, SEVERITY_TERMS)
    severity = min(2.0, sum(SEVERITY_TERMS[t] for t in severity_terms))
    proximity = 0.5 if find_terms(text_norm, PROXIMITY_TERMS) else 0.0
    scores, terms = {}, {}
    for cat in config.CATEGORIES:
        hits = find_terms(text_norm, CATEGORY_TERMS[cat])
        raw = sum(CATEGORY_TERMS[cat][t] for t in hits)
        if raw > 0:
            raw += severity * min(1.0, raw / 2.0) + proximity
        scores[cat] = float(min(5, round(raw)))
        terms[cat] = hits
    if max(scores.values()) == 0:
        cat = TOPIC_TO_CATEGORY.get((topics or ["macro"])[0], "economic")
        scores[cat] = 1.0
    return RiskResult(scores, terms, severity)


def weighted_risk(scores: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """Σ α_c × R_c (0..5)."""
    w = weights or config.CATEGORY_WEIGHTS
    return float(sum(w[c] * scores.get(c, 0.0) for c in config.CATEGORIES))
