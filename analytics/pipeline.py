"""End-to-end analytical pipeline.

COLLECTION → CLEANING → LANGUAGE DETECTION → DEDUPLICATION → RELEVANCE →
EVENT CLASSIFICATION → IMPACT SCORING → DEPARTMENT MAPPING → WEIGHTING →
INDICES → HISTORY → FORECASTS → VALIDATION

Every run is stored with a run_id, the model version and the full parameter
set, so that the same inputs and settings reproduce the same numbers.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import date, datetime

import numpy as np
import pandas as pd

import config
from analytics.department_index import department_indices
from analytics.event_scoring import compute_event_impact
from analytics.external_scoring import score_indicators
from analytics.forecasting import ewma_forecast, regression_forecast
from analytics.impact_index import category_breakdown, combined_index, news_index
from analytics.news_weighting import (apply_weights, business_significance, detect_horizon,
                                      detect_scope)
from analytics.reliability import add_reliability
from collectors.indicator_collector import collect_forecast, collect_indicators
from collectors.social_collector import collect_social
from collectors.news_collector import collect_news
from collectors.source_registry import SOURCE_BY_ID, reliability_of
from database.db import insert_many, session
from database.init_db import init_db
from models.department_mapper import map_departments
from models.lexicon import INDICATOR_LINKS
from models.model_validation import cross_validate_relevance_model, validate_against_labels
from models.risk_classifier import classify_risk
from models.sentiment import classify_direction
from processing.cleaner import clean_text, normalize_for_matching
from processing.deduplication import detect_duplicates, fingerprint
from processing.language_detection import detect_language
from processing.relevance import classify_relevance


def _linked_indicator(text_norm: str, horizon: str) -> str | None:
    if horizon == "regulatory":  # future regulatory change is not in today's measured data
        return None
    for ind, patterns in INDICATOR_LINKS.items():
        if any(re.search(p, text_norm) for p in patterns):
            return ind
    return None


def analyze_news(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (events, department_impacts) for raw news rows (no DB access)."""
    recs, dep_rows = [], []
    for _, r in raw.iterrows():
        title, text = clean_text(r["title"]), clean_text(r.get("text", ""))
        norm = normalize_for_matching(f"{title} {text}")
        rel = classify_relevance(title, text)
        dr = classify_direction(norm) if rel.relevant else None
        risk = classify_risk(norm, rel.relevant, rel.topics)
        scope = detect_scope(norm)
        d_coef = config.DIRECT_IMPACT[scope]
        score = compute_event_impact(dr.direction if dr else 0, d_coef, risk.scores, relevant=rel.relevant)
        horizon = detect_horizon(norm)
        recs.append({
            "news_id": r["news_id"], "title": title, "text": text, "source_id": r["source_id"],
            "source_name": SOURCE_BY_ID[r["source_id"]].name if r["source_id"] in SOURCE_BY_ID else r["source_id"],
            "url": r.get("url", ""), "published_at": pd.to_datetime(r["published_at"]).date(),
            "collected_at": r.get("collected_at"), "data_status": r.get("data_status", "demo"),
            "language": detect_language(f"{title} {text}"), "fingerprint": fingerprint(title, text),
            "relevant": int(rel.relevant), "relevance_score": rel.score, "rule_score": rel.rule_score,
            "ml_score": rel.ml_score, "direction": score.direction, "direction_score": dr.score if dr else 0.0,
            "direction_note": dr.note if dr else "не относится к компании",
            "scope": scope if rel.relevant else "n/a", "direct_coefficient": score.direct_coefficient,
            "weighted_risk": score.weighted_risk, "magnitude": score.magnitude, "impact": score.impact,
            **{f"risk_{c}": score.risk_scores[c] for c in config.CATEGORIES},
            "risk_terms": {c: [t.strip() for t in risk.terms[c]] for c in config.CATEGORIES},
            "horizon": horizon, "half_life": config.HALF_LIFE_DAYS[horizon],
            "linked_indicator": _linked_indicator(norm, horizon) if rel.relevant else None,
            "source_reliability": reliability_of(r["source_id"]),
            "signals": {"topics": rel.topics, "locations": rel.locations, "negative_context": rel.negative_context,
                        "direction_reasons": dr.reasons if dr else []},
            "label_relevant": r.get("label_relevant", np.nan), "label_direction": r.get("label_direction", np.nan),
            "_norm": norm,
        })
    ev = pd.DataFrame(recs)

    # duplicates only among relevant items; irrelevant items form their own clusters
    relevant = ev[ev["relevant"] == 1]
    dedup = detect_duplicates(relevant[["news_id", "title", "text", "url", "published_at",
                                        "source_reliability", "source_id"]]) if not relevant.empty else pd.DataFrame()
    dcols = ["news_id", "cluster_id", "novelty_label", "novelty", "dup_similarity", "dup_of"]
    ev = ev.merge(dedup[dcols] if not dedup.empty else pd.DataFrame(columns=dcols), on="news_id", how="left")
    ev["cluster_id"] = ev["cluster_id"].fillna("IRR-" + ev["news_id"])
    # a "repeat" that changes the direction of the event, or confirms that a
    # warning has materialised, is a meaningful update
    ev["event_type"] = [_event_type(e) for _, e in ev.iterrows()]
    dir_by_id = ev.set_index("news_id")["direction"]
    warn_by_id = ev.set_index("news_id")["event_type"].str.endswith("_warning")
    flip = (ev["novelty_label"] == "repeat") & ev["dup_of"].notna() & (
        (ev["dup_of"].map(dir_by_id) != ev["direction"])
        | (ev["dup_of"].map(warn_by_id).fillna(False).astype(bool) & ~ev["event_type"].str.endswith("_warning")))
    ev.loc[flip, "novelty_label"] = "update"
    ev.loc[flip, "novelty"] = config.NOVELTY_LEVELS["update"]
    ev["novelty_label"] = ev["novelty_label"].fillna("new")
    ev["novelty"] = ev["novelty"].fillna(config.NOVELTY_LEVELS["new"])

    sig, sig_lbl = [], []
    for _, e in ev.iterrows():
        if not e["relevant"]:
            sig.append(0.0); sig_lbl.append("not relevant")
            continue
        deps = map_departments(e["_norm"], {c: e[f"risk_{c}"] for c in config.CATEGORIES}, e["magnitude"])
        for d in deps:
            dep_rows.append({"news_id": e["news_id"], "department_id": d.department_id,
                             "coefficient": d.coefficient, "explanation": d.explanation})
        n_ops = len([d for d in deps if d.department_id != "management"])
        v, lbl = business_significance(n_ops, e["scope"], max(e[f"risk_{c}"] for c in config.CATEGORIES))
        sig.append(v); sig_lbl.append(lbl)
    ev["significance"], ev["significance_label"] = sig, sig_lbl
    ev = add_reliability(ev)
    ev["explanation"] = [_explain(e) for _, e in ev.iterrows()]
    return ev.drop(columns=["_norm"]), pd.DataFrame(dep_rows, columns=["news_id", "department_id",
                                                                        "coefficient", "explanation"])


def _event_type(e) -> str:
    if not e["relevant"]:
        return "irrelevant"
    t = normalize_for_matching(e["title"] + " " + e["text"])
    if re.search(r"(warn|предупрежд|угроз|expected|forecast (that|of|for)|outlook|may |могут|possible|возможн)", t) and \
            e["direction"] <= 0:
        return f"{e['horizon']}_warning"
    return e["horizon"]


def _explain(e) -> str:
    """Короткое пояснение простым языком (формулы — на странице «Новости» в раскрывающемся блоке)."""
    from utils.labels import SCOPE, ru_num

    if not e["relevant"]:
        neg = e["signals"]["negative_context"]
        return ("Не относится к деятельности компании" + (f" (тема: {', '.join(n.strip() for n in neg)})" if neg else "")
                + " — в индексе не учитывается.")
    cats = ", ".join(f"{config.CATEGORY_LABELS[c]} — {e[f'risk_{c}']:.0f} из 5" for c in config.CATEGORIES
                     if e[f"risk_{c}"] > 0)
    reasons = "; ".join(r.lstrip("+− ").strip() for r in e["signals"]["direction_reasons"][:3])
    if e["direction"] > 0:
        head = "Хорошо для компании" + (f": {reasons}" if reasons else "")
    elif e["direction"] < 0:
        head = "Плохо для компании" + (f": {reasons}" if reasons else "")
    else:
        head = f"Влияние пока неясно ({e['direction_note']})"
    tail = f" Итоговая оценка: {ru_num(e['impact'])} по шкале от −5 до +5."
    if e["direction"] == 0 and e["magnitude"] > 0:
        tail += f" Возможная сила, если ситуация прояснится: {ru_num(e['magnitude'], 1, False)}."
    return f"{head}. Масштаб: {SCOPE.get(e['scope'], e['scope'])}. Затронутые сферы: {cats}.{tail}"


def compute_history(events: pd.DataFrame, dep_impacts: pd.DataFrame, ind_hist: pd.DataFrame,
                    end: date, days: int = config.HISTORY_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dep_rows = [], []
    for d in pd.date_range(end=pd.Timestamp(end), periods=days, freq="D"):
        ind = score_indicators(ind_hist, d)
        overlap = set(ind.dropna(subset=["impact_score"])["indicator_id"])
        w = apply_weights(events, d, overlap)
        active = w[w["effective_weight"] > 0]
        ni = news_index(active)
        ci = combined_index(active, ind)
        ext = ind.dropna(subset=["impact_score"])
        ext_val = float((ext["impact_score"] * ext["effective_weight"]).sum() / ext["effective_weight"].sum()) \
            if not ext.empty and ext["effective_weight"].sum() > 0 else np.nan
        cats = category_breakdown(active).set_index("category")["contribution"]
        e = ind.set_index("indicator_id")["impact_score"]
        rows.append({"index_date": d.date(), "news_index": ni.value, "external_index": ext_val,
                     "combined_index": ci.value, "news_weight": ci.components.get("news_weight", 0.0),
                     "external_weight": ci.components.get("external_weight", 0.0), "n_events": len(active),
                     **{c: cats.get(c, np.nan) for c in config.CATEGORIES}, "status": ci.status,
                     # regression features (indicator impact scores)
                     "f_gold": e.get("gold_price"), "f_usd": e.get("usd_kgs"),
                     "f_energy": np.nanmean([e.get("electricity_tariff", np.nan), e.get("river_flow", np.nan)]),
                     "f_weather": np.nanmean([e.get("temperature", np.nan), e.get("precipitation", np.nan),
                                              e.get("road_access", np.nan)])})
        di = department_indices(active, dep_impacts, ind)
        for _, r in di.iterrows():
            dep_rows.append({"index_date": d.date(), "department_id": r["department_id"],
                             "index_value": r["index_value"], "evidence": r["evidence"],
                             "n_events": r["n_events"], "status": r["status"]})
    return pd.DataFrame(rows), pd.DataFrame(dep_rows)


def run_pipeline(mode: str | None = None, db_path=None, reference_date: date | None = None) -> dict:
    mode = (mode or config.DATA_MODE).lower()
    init_db(db_path)
    raw_news, news_report = collect_news(mode)
    ind_hist, ind_report = collect_indicators(mode)
    social, social_report = collect_social(mode)
    forecast, fc_report = collect_forecast(mode)
    ind_report = ind_report + social_report + [fc_report]
    if reference_date is None:
        reference_date = date.today() if mode == "live" else pd.to_datetime(raw_news["published_at"]).max().date()

    events, dep = analyze_news(raw_news)
    run_id = f"RUN-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    events["event_id"] = run_id + ":" + events["news_id"]
    dep["event_id"] = run_id + ":" + dep["news_id"]

    ind_now = score_indicators(ind_hist, reference_date)
    overlap = set(ind_now.dropna(subset=["impact_score"])["indicator_id"])
    weighted = apply_weights(events, reference_date, overlap)
    hist, dep_hist = compute_history(events, dep, ind_hist, reference_date)

    feat = hist.set_index(pd.to_datetime(hist["index_date"]))
    frame = feat.rename(columns={"f_gold": "gold", "f_usd": "usd", "f_energy": "energy",
                                 "f_weather": "weather", "news_index": "news"})
    label = ("ILLUSTRATIVE — computed from DEMO data; not a real forecast" if mode != "live"
             else "Experimental — validate before use")
    ew = ewma_forecast(frame["combined_index"], horizon=config.FORECAST_HORIZON, label=label)
    rg = regression_forecast(frame, label=label)

    validation = validate_against_labels(events) + cross_validate_relevance_model()
    for fc in (ew, rg):
        for k, v in fc.metrics.items():
            validation.append({"model": f"forecast {fc.method}", "metric": k, "value": float(v),
                               "n_samples": int(fc.metrics.get("n_test", 0)), "note": "chronological split"})
        if fc.status != "ok":
            validation.append({"model": f"forecast {fc.method}", "metric": "status", "value": np.nan,
                               "n_samples": 0, "note": fc.label})

    with session(db_path) as conn:
        conn.execute("INSERT INTO analysis_runs VALUES (?,?,?,?,?,?,?)",
                     (run_id, datetime.now().isoformat(timespec="seconds"), reference_date.isoformat(),
                      config.MODEL_VERSION, json.dumps(config.model_parameters()), mode,
                      json.dumps({"news": news_report, "indicators": ind_report}, ensure_ascii=False)))
        conn.executemany(
            "INSERT OR IGNORE INTO news (news_id,title,text,source_id,url,published_at,collected_at,language,"
            "fingerprint,data_status,processing_status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            [(e.news_id, e.title, e.text, e.source_id, e.url, str(e.published_at), str(e.collected_at),
              e.language, e.fingerprint, e.data_status, "processed") for e in events.itertuples()])
        conn.execute("UPDATE news SET processing_status='processed'")
        cols = ["event_id", "news_id", "relevant", "relevance_score", "rule_score", "ml_score", "direction",
                "direction_score", "direction_note", "scope", "direct_coefficient", "weighted_risk", "magnitude",
                "impact", "source_reliability", "significance", "significance_label", "novelty", "novelty_label",
                "cluster_id", "horizon", "half_life", "temporal_decay", "weight", "dedup_factor", "overlap_factor",
                "effective_weight", "contribution", "confirmation", "completeness", "reliability",
                "reliability_status", "linked_indicator", "event_type", "explanation", "signals"]
        insert_many(conn, "analyzed_events", [{"run_id": run_id, **{c: r[c] for c in cols}}
                                              for _, r in weighted.iterrows()])
        insert_many(conn, "risk_scores", [{"event_id": r["event_id"], "category": c, "score": r[f"risk_{c}"],
                                           "terms": r["risk_terms"][c]}
                                          for _, r in events.iterrows() for c in config.CATEGORIES])
        insert_many(conn, "department_impacts", dep[["event_id", "department_id", "coefficient",
                                                     "explanation"]].to_dict("records"))
        conn.execute("DELETE FROM indicator_history")
        insert_many(conn, "indicator_history", ind_hist[["indicator_id", "obs_date", "value", "source",
                                                         "data_status"]].to_dict("records"))
        conn.execute("DELETE FROM external_indicators")
        insert_many(conn, "external_indicators", [{
            "indicator_id": r.indicator_id, "name": r.name, "unit": r.unit, "source": r.source,
            "direction": r.direction, "weight": r.weight, "current_value": r.value,
            "previous_value": r.previous_value, "current_date": str(r.obs_date.date()) if pd.notna(r.obs_date) else None,
            "baseline_mean": r.baseline_mean, "baseline_std": r.baseline_std, "z_score": r.z_score,
            "impact_score": r.impact_score, "data_status": r.data_status, "quality_note": r.quality_note,
            "run_id": run_id} for r in ind_now.itertuples()])
        insert_many(conn, "company_index_history", [
            {"run_id": run_id, **{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()
                                  if not k.startswith("f_")}} for r in hist.to_dict("records")])
        insert_many(conn, "department_index_history", [{"run_id": run_id, **r} for r in dep_hist.to_dict("records")])
        for fc in (ew, rg):
            if fc.status == "ok":
                insert_many(conn, "forecasts", [{"run_id": run_id, "method": fc.method,
                                                 "target_date": str(r["date"].date()), "value": r["value"],
                                                 "lower": None if pd.isna(r["lower"]) else r["lower"],
                                                 "upper": None if pd.isna(r["upper"]) else r["upper"],
                                                 "label": fc.label} for _, r in fc.forecast.iterrows()])
        insert_many(conn, "model_validation_results", [{"run_id": run_id, **v} for v in validation])
        conn.executemany("INSERT OR IGNORE INTO social_posts VALUES (?,?,?,?,?,?)",
                         [(r.post_id, str(r.published_at), r.platform, r.text, r.url, r.data_status)
                          for r in social.itertuples()])
        conn.execute("DELETE FROM weather_forecast")
        conn.executemany("INSERT INTO weather_forecast VALUES (?,?,?,?,?,?,?,?,?)",
                         [(str(r.forecast_date), r.t_max, r.t_min, r.precip_mm, r.snow_cm, r.wind_ms, r.source,
                           r.data_status, datetime.now().isoformat(timespec="seconds")) for r in forecast.itertuples()])

    if mode != "live":
        from analytics.feedback import seed_demo_feedback

        seed_demo_feedback(events, dep, db_path)

    return {"run_id": run_id, "reference_date": reference_date, "mode": mode, "n_news": len(events),
            "n_relevant": int(events["relevant"].sum()), "index": hist["combined_index"].iloc[-1],
            "news_report": news_report, "indicator_report": ind_report}


if __name__ == "__main__":
    print(run_pipeline())
