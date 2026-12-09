"""Relevance classification: rule-based context score + TF-IDF / Logistic Regression.

Rule score
  * each distinct business topic group hit adds 0.35 (a single generic word is
    therefore not enough on its own: one group = 0.35 < threshold);
  * a relevant location (Kyrgyzstan, Talas, Jeruy, ...) adds 0.2 only if at
    least one business topic was found;
  * each non-business context term (sport, entertainment, ...) subtracts 0.5,
    which is how "boxer wins gold medal" is rejected despite the word "gold".
ML score
  * character n-gram TF-IDF (robust for RU/KY morphology) + logistic regression
    trained on data/relevance_training.csv (a separate labelled seed set, not
    the demo news, so validation on the demo news is not leaked).
Final score = w_rule * rule + (1 - w_rule) * ml; relevant if >= threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import config
from models.lexicon import LOCATION_TERMS, NEGATIVE_CONTEXT, TOPIC_GROUPS, find_terms
from processing.cleaner import normalize_for_matching


@dataclass
class RelevanceResult:
    relevant: bool
    score: float
    rule_score: float
    ml_score: float
    topics: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    negative_context: list[str] = field(default_factory=list)


def rule_relevance(text_norm: str) -> tuple[float, list[str], list[str], list[str]]:
    topics = [g for g, terms in TOPIC_GROUPS.items() if find_terms(text_norm, terms)]
    locations = find_terms(text_norm, LOCATION_TERMS)
    negatives = find_terms(text_norm, NEGATIVE_CONTEXT)
    # gold-market information is core to a gold producer's revenue: counts double
    score = 0.35 * (len(topics) + (1 if "gold_market" in topics else 0))
    if topics and locations:
        score += 0.2
    score -= 0.5 * len(negatives)
    return max(0.0, min(1.0, score)), topics, locations, negatives


@lru_cache(maxsize=1)
def get_relevance_model() -> Pipeline:
    data = pd.read_csv(config.RELEVANCE_TRAINING)
    if config.FEEDBACK_TRAINING.exists():  # примеры из оценок сотрудников (дообучение)
        fb = pd.read_csv(config.FEEDBACK_TRAINING)
        if not fb.empty:
            data = pd.concat([data, fb[["text", "relevant"]]], ignore_index=True)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", random_state=0)),
    ])
    model.fit(data["text"].map(normalize_for_matching), data["relevant"])
    return model


def classify_relevance(title: str, text: str) -> RelevanceResult:
    norm = normalize_for_matching(f"{title} {text}")
    rule, topics, locs, negs = rule_relevance(norm)
    ml = float(get_relevance_model().predict_proba([norm])[0, 1])
    w = config.RELEVANCE_RULE_WEIGHT
    score = round(w * rule + (1 - w) * ml, 4)
    return RelevanceResult(score >= config.RELEVANCE_THRESHOLD, score, round(rule, 4), round(ml, 4),
                           topics, locs, negs)
