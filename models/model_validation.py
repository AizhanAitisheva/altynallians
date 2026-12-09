"""Validation of the NLP components against expert labels.

IMPORTANT for interpretation: the rule lexicon was developed while looking at
the demonstration texts, so agreement on the demo set is IN-SAMPLE and does
not prove real-world accuracy. The ML relevance model is trained on a
separate seed set and evaluated by stratified cross-validation; real accuracy
must be measured on a labelled sample of real news.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config
from processing.cleaner import normalize_for_matching
from processing.relevance import get_relevance_model


def validate_against_labels(events: pd.DataFrame) -> list[dict]:
    rows = []
    lab = events.dropna(subset=["label_relevant"]) if "label_relevant" in events else pd.DataFrame()
    if lab.empty:
        return [{"model": "pipeline", "metric": "status", "value": np.nan, "n_samples": 0,
                 "note": "no expert labels available"}]
    y, p = lab["label_relevant"].astype(int), lab["relevant"].astype(int)
    note = "in-sample: rule lexicon tuned on the demo set"
    for name, fn in [("accuracy", accuracy_score), ("precision", precision_score),
                     ("recall", recall_score), ("f1", f1_score)]:
        rows.append({"model": "relevance (rules + ML)", "metric": name, "value": float(fn(y, p)),
                     "n_samples": len(lab), "note": note})
    both = lab[(lab["label_relevant"] == 1) & (lab["relevant"] == 1)]
    if len(both):
        yd, pd_ = both["label_direction"].astype(int), both["direction"].astype(int)
        rows.append({"model": "direction (company perspective)", "metric": "accuracy",
                     "value": float(accuracy_score(yd, pd_)), "n_samples": len(both), "note": note})
        rows.append({"model": "direction (company perspective)", "metric": "macro_f1",
                     "value": float(f1_score(yd, pd_, average="macro")), "n_samples": len(both), "note": note})
    return rows


def cross_validate_relevance_model(folds: int = 5) -> list[dict]:
    data = pd.read_csv(config.RELEVANCE_TRAINING)
    X = data["text"].map(normalize_for_matching)
    y = data["relevant"].astype(int)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=0)
    pred = cross_val_predict(get_relevance_model(), X, y, cv=cv)
    note = f"{folds}-fold stratified CV on the seed training set (ML component only)"
    return [{"model": "relevance ML (TF-IDF + LogReg)", "metric": m, "value": float(fn(y, pred)),
             "n_samples": len(data), "note": note}
            for m, fn in [("accuracy", accuracy_score), ("f1", f1_score)]]
