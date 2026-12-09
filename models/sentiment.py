"""Impact direction from the perspective of Alliance Altyn (not emotional tone).

Each matched business pattern contributes a signed polarity (see
models.lexicon.DIRECTION_PATTERNS). Examples:
  * "gold price rises"          -> positive (revenue)
  * "electricity tariffs rise"  -> negative (cost)
  * "salaries up 18%"           -> negative (labour cost), although it sounds positive
  * "ministry denies rumours of licence revocation" -> positive
Rules:
  * |net polarity| < DIRECTION_THRESHOLD           -> 0 (neutral)
  * strong positive AND strong negative signals    -> 0, flagged "mixed"
  * exchange-rate news                               -> 0, flagged "exposure":
    the direction depends on business exposure and is quantified by the
    USD/KGS indicator with exposure coefficients instead.
  * neutral markers ("unchanged", "no damage") dampen weak signals.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import config
from models.lexicon import DIRECTION_PATTERNS, FX_PATTERN, NEUTRAL_MARKERS


@dataclass
class DirectionResult:
    direction: int
    score: float
    positive: float
    negative: float
    note: str
    reasons: list[str] = field(default_factory=list)


def classify_direction(text_norm: str) -> DirectionResult:
    pos = neg = 0.0
    reasons: list[str] = []
    for pattern, weight, reason in DIRECTION_PATTERNS:
        if re.search(pattern, text_norm):
            if weight > 0:
                pos += weight
            else:
                neg += -weight
            label = f"{'+' if weight > 0 else '−'} {reason}"
            if label not in reasons:
                reasons.append(label)
    net = pos - neg
    neutral_hits = sum(1 for p in NEUTRAL_MARKERS if re.search(p, text_norm))
    if neutral_hits and abs(net) < 2:
        net *= 0.3

    if re.search(FX_PATTERN, text_norm) and abs(net) < 2:
        return DirectionResult(0, round(net, 2), pos, neg,
                               "зависит от валютной позиции компании (учитывается через показатель «Курс доллара»)", reasons)
    if pos >= 1.5 and neg >= 1.5 and abs(net) < 1.0:
        return DirectionResult(0, round(net, 2), pos, neg, "смешанное: есть и сильные плюсы, и сильные минусы", reasons)
    if abs(net) < config.DIRECTION_THRESHOLD:
        note = "нейтральное" if (pos + neg) == 0 or neutral_hits else "неясное: слабые признаки"
        return DirectionResult(0, round(net, 2), pos, neg, note, reasons)
    return DirectionResult(1 if net > 0 else -1, round(net, 2), pos, neg,
                           "хорошо для компании" if net > 0 else "плохо для компании", reasons)
