"""Duplicate and update detection.

Two publications describe the same underlying event when, within a time
window, they have the same URL, the same normalised title, a high TF-IDF text
similarity, or a high overlap of language-independent concepts (so that RU,
KY and EN reports of one snowfall are grouped together).

Novelty U_i:  first report = new (1.0); similarity >= repeat threshold =
repeated information (0.2); between the two thresholds = meaningful update (0.5).
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import config
from models.lexicon import CONCEPTS, find_terms
from processing.cleaner import normalize_for_matching, normalize_title


def concepts_of(text_norm: str) -> set[str]:
    return {c for c, stems in CONCEPTS.items() if find_terms(text_norm, stems)}


def fingerprint(title: str, text: str) -> str:
    norm = normalize_for_matching(f"{title} {text}")
    concepts = sorted(concepts_of(norm))
    base = "|".join(concepts) if len(concepts) >= 2 else normalize_title(title)
    return hashlib.sha1(base.encode("utf-8")).hexdigest()[:16]


def _concept_similarity(a: set[str], b: set[str]) -> float:
    """Overlap coefficient of language-independent concepts (needs >= 3 shared concepts)."""
    shared = a & b
    if len(shared) < 3:
        return 0.0
    return len(shared) / min(len(a), len(b))


def detect_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Assign cluster_id, novelty label/value and similarity to each news item.

    df needs: news_id, title, text, url, published_at, source_reliability.
    """
    out = df.copy()
    out["published_at"] = pd.to_datetime(out["published_at"])
    out = out.sort_values(["published_at", "source_reliability", "news_id"],
                          ascending=[True, False, True]).reset_index(drop=True)
    docs = (out["title"].fillna("") + " " + out["text"].fillna("")).map(normalize_for_matching)
    if len(out) > 1:
        tfidf = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True).fit_transform(docs)
        sim = cosine_similarity(tfidf)
    else:
        sim = np.ones((len(out), len(out)))
    concept_sets = [concepts_of(d) for d in docs]
    titles = out["title"].map(normalize_title).tolist()
    urls = out["url"].fillna("").tolist()

    cluster_ids, novelty_labels, best_sims, matched = [], [], [], []
    window = pd.Timedelta(days=config.DEDUP_WINDOW_DAYS)
    for i in range(len(out)):
        best_j, best_s = None, 0.0
        for j in range(i):
            if out.at[i, "published_at"] - out.at[j, "published_at"] > window:
                continue
            if urls[i] and urls[i] == urls[j]:
                s = 1.0
            elif titles[i] == titles[j]:
                s = 1.0
            else:
                s = max(float(sim[i, j]), _concept_similarity(concept_sets[i], concept_sets[j]))
            if s > best_s:
                best_j, best_s = j, s
        if best_j is not None and best_s >= config.DEDUP_UPDATE_SIMILARITY:
            cluster_ids.append(cluster_ids[best_j])
            novelty_labels.append("repeat" if best_s >= config.DEDUP_REPEAT_SIMILARITY else "update")
            matched.append(out.at[best_j, "news_id"])
        else:
            cluster_ids.append(f"EVT-{out.at[i, 'news_id']}")
            novelty_labels.append("new")
            matched.append(None)
        best_sims.append(round(best_s, 3))
    out["cluster_id"] = cluster_ids
    out["novelty_label"] = novelty_labels
    out["novelty"] = out["novelty_label"].map(config.NOVELTY_LEVELS)
    out["dup_similarity"] = best_sims
    out["dup_of"] = matched
    return out
