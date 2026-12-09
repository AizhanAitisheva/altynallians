"""Event impact score  I_i = P_i × D_i × Σ_c(α_c × R_ic)   (section 8.2)

P_i  direction (-1, 0, +1)
D_i  direct impact coefficient (0..1)
α_c  category weight (Σ α_c = 1)
R_ic category score (0..5)
Because Σα = 1 and R ≤ 5, |I_i| ≤ 5 by construction; the result is clipped
anyway as a safeguard against misconfigured weights.

The unsigned magnitude M_i = D_i × Σ α_c R_ic is stored separately: for a
neutral / uncertain direction I_i = 0, but M_i still shows how much the event
could matter once its direction becomes clear.
"""
from __future__ import annotations

import config
from database.models import EventScore


def validate_weights(weights: dict[str, float], tol: float = 1e-9) -> None:
    missing = set(config.CATEGORIES) - set(weights)
    if missing:
        raise ValueError(f"missing category weights: {sorted(missing)}")
    if any(w < 0 for w in weights.values()):
        raise ValueError("category weights must be non-negative")
    if abs(sum(weights[c] for c in config.CATEGORIES) - 1.0) > tol:
        raise ValueError(f"category weights must sum to 1, got {sum(weights.values()):.6f}")


def compute_event_impact(direction: int, direct_coefficient: float, risk_scores: dict[str, float],
                         weights: dict[str, float] | None = None, relevant: bool = True) -> EventScore:
    w = weights or config.CATEGORY_WEIGHTS
    validate_weights(w)
    if direction not in (-1, 0, 1):
        raise ValueError("direction must be -1, 0 or +1")
    if not 0 <= direct_coefficient <= 1:
        raise ValueError("direct impact coefficient must be within [0, 1]")
    scores = {c: float(min(5.0, max(0.0, risk_scores.get(c, 0.0)))) for c in config.CATEGORIES}
    if not relevant:
        return EventScore(direction=0, direct_coefficient=0.0, risk_scores={c: 0.0 for c in scores},
                          weighted_risk=0.0, magnitude=0.0, impact=0.0)
    weighted = sum(w[c] * scores[c] for c in config.CATEGORIES)
    magnitude = min(5.0, direct_coefficient * weighted)
    impact = max(-5.0, min(5.0, direction * magnitude))
    return EventScore(direction=direction, direct_coefficient=direct_coefficient, risk_scores=scores,
                      weighted_risk=round(weighted, 6), magnitude=round(magnitude, 6), impact=round(impact, 6))
