"""Single analytical entry point for the dashboard and the digest.

load_run() reads the latest stored analysis; compute_snapshot() applies user
filters and recomputes weights, indices, categories, department indices and
the filtered history with the same functions used by the pipeline. No page
holds its own numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import config
from analytics.department_index import department_indices
from analytics.external_scoring import score_indicators
from analytics.impact_index import (IndexResult, category_breakdown, category_indices, combined_index,
                                    news_index)
from analytics.news_weighting import apply_weights
from collectors.source_registry import SOURCE_BY_ID
from database.db import read_df, table_count


@dataclass
class RunData:
    run: dict
    events: pd.DataFrame          # analyzed events joined with news, risk scores pivoted
    dept_impacts: pd.DataFrame
    indicator_history: pd.DataFrame
    company_history: pd.DataFrame
    department_history: pd.DataFrame
    forecasts: pd.DataFrame
    validation: pd.DataFrame
    notifications: pd.DataFrame
    social: pd.DataFrame = field(default_factory=pd.DataFrame)
    forecast: pd.DataFrame = field(default_factory=pd.DataFrame)


def has_data(db_path=None) -> bool:
    return table_count("analysis_runs", db_path) > 0


def load_run(db_path=None, run_id: str | None = None) -> RunData:
    runs = read_df("SELECT * FROM analysis_runs ORDER BY started_at DESC", db_path=db_path)
    run = runs[runs["run_id"] == run_id].iloc[0] if run_id else runs.iloc[0]
    rid = run["run_id"]
    p = {"r": rid}
    ev = read_df("""SELECT e.*, n.title, n.text, n.url, n.published_at, n.collected_at, n.language,
                    n.source_id, n.data_status, n.fingerprint
                    FROM analyzed_events e JOIN news n USING(news_id) WHERE e.run_id = :r""", p, db_path)
    risk = read_df("""SELECT r.event_id, r.category, r.score, r.terms FROM risk_scores r
                      JOIN analyzed_events e USING(event_id) WHERE e.run_id = :r""", p, db_path)
    piv = risk.pivot(index="event_id", columns="category", values="score").add_prefix("risk_").reset_index()
    ev = ev.merge(piv, on="event_id", how="left")
    ev["published_at"] = pd.to_datetime(ev["published_at"])
    ev["signals"] = ev["signals"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    ev["source_name"] = ev["source_id"].map(lambda s: SOURCE_BY_ID[s].name if s in SOURCE_BY_ID else s)
    ev["linked_indicator"] = ev["linked_indicator"].where(ev["linked_indicator"].notna(), None)
    dep = read_df("""SELECT d.* FROM department_impacts d JOIN analyzed_events e USING(event_id)
                     WHERE e.run_id = :r""", p, db_path)
    ind = read_df("SELECT * FROM indicator_history", db_path=db_path)
    hist = read_df("SELECT * FROM company_index_history WHERE run_id = :r ORDER BY index_date", p, db_path)
    hist["index_date"] = pd.to_datetime(hist["index_date"])
    dh = read_df("SELECT * FROM department_index_history WHERE run_id = :r", p, db_path)
    dh["index_date"] = pd.to_datetime(dh["index_date"])
    fc = read_df("SELECT * FROM forecasts WHERE run_id = :r", p, db_path)
    val = read_df("SELECT * FROM model_validation_results WHERE run_id = :r", p, db_path)
    notes = read_df("SELECT * FROM notification_logs ORDER BY id DESC LIMIT 50", db_path=db_path)
    from analytics.social import analyze_posts

    social = read_df("SELECT * FROM social_posts", db_path=db_path)
    social = analyze_posts(social) if not social.empty else social
    weather = read_df("SELECT * FROM weather_forecast ORDER BY forecast_date", db_path=db_path)
    return RunData(run.to_dict(), ev, dep, ind, hist, dh, fc, val, notes, social, weather)


@dataclass
class Snapshot:
    as_of: pd.Timestamp
    start: pd.Timestamp
    events: pd.DataFrame            # filtered events with weights at as_of
    active: pd.DataFrame            # events with effective weight > 0
    news: IndexResult
    combined: IndexResult
    external_index: float | None
    categories: pd.DataFrame
    indicators: pd.DataFrame
    departments: pd.DataFrame
    departments_prev: pd.DataFrame
    history: pd.DataFrame
    previous_value: float | None
    reliability: dict = field(default_factory=dict)
    filters_active: bool = False
    prev_events: pd.DataFrame = field(default_factory=pd.DataFrame)
    prev_indicators: pd.DataFrame = field(default_factory=pd.DataFrame)
    category_index: pd.DataFrame = field(default_factory=pd.DataFrame)
    category_index_prev: pd.DataFrame = field(default_factory=pd.DataFrame)


def indicator_scores_by_day(indicator_history: pd.DataFrame, days: list[pd.Timestamp]) -> dict:
    return {d: score_indicators(indicator_history, d) for d in days}


def filter_events(events: pd.DataFrame, dept_impacts: pd.DataFrame, sources=None, categories=None,
                  departments=None, search: str = "") -> pd.DataFrame:
    ev = events
    if sources:
        ev = ev[ev["source_id"].isin(sources)]
    if categories:
        mask = np.zeros(len(ev), dtype=bool)
        for c in categories:
            mask |= ev[f"risk_{c}"].fillna(0).to_numpy() > 0
        ev = ev[mask]
    if departments:
        ids = set(dept_impacts[dept_impacts["department_id"].isin(departments)]["event_id"])
        ev = ev[ev["event_id"].isin(ids)]
    if search:
        s = search.lower()
        ev = ev[ev["title"].str.lower().str.contains(s, regex=False) | ev["text"].str.lower().str.contains(s, regex=False)]
    return ev


def compute_snapshot(data: RunData, start: date, end: date, sources=None, categories=None,
                     departments=None, include_indicators: bool = True, indicator_cache: dict | None = None
                     ) -> Snapshot:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    ev = filter_events(data.events, data.dept_impacts, sources, categories, departments)
    # the date range is the analysis window: only news published inside it is used
    ev = ev[(ev["published_at"] >= start) & (ev["published_at"] <= end)]
    days = list(pd.date_range(start, end, freq="D"))
    cache = indicator_cache if indicator_cache is not None else {}
    for d in days + [end - pd.Timedelta(days=1)]:
        if d not in cache:
            cache[d] = score_indicators(data.indicator_history, d)

    def at(day: pd.Timestamp):
        ind = cache[day] if include_indicators else cache[day].iloc[0:0]
        overlap = set(ind.dropna(subset=["impact_score"])["indicator_id"]) if include_indicators else set()
        return apply_weights(ev, day, overlap), ind

    weighted, ind_now = at(end)
    active = weighted[weighted["effective_weight"] > 0]
    ni = news_index(active)
    ci = combined_index(active, ind_now)
    ext = ind_now.dropna(subset=["impact_score"])
    ext_idx = float((ext["impact_score"] * ext["effective_weight"]).sum() / ext["effective_weight"].sum()) \
        if not ext.empty and ext["effective_weight"].sum() > 0 else None

    hist_rows = []
    for d in days:
        w, ind = at(d)
        a = w[w["effective_weight"] > 0]
        c = combined_index(a, ind)
        n = news_index(a)
        cats = category_breakdown(a).set_index("category")
        hist_rows.append({"index_date": d, "combined_index": c.value, "news_index": n.value,
                          "n_events": len(a), **{f"contrib_{k}": cats.at[k, "contribution"] for k in config.CATEGORIES},
                          **{f"intensity_{k}": cats.at[k, "intensity"] for k in config.CATEGORIES}})
    history = pd.DataFrame(hist_rows)

    prev_w, prev_ind = at(end - pd.Timedelta(days=1))
    prev_active = prev_w[prev_w["effective_weight"] > 0]
    prev = combined_index(prev_active, prev_ind).value

    dept = department_indices(active, data.dept_impacts, ind_now if include_indicators else None)
    dept_prev = department_indices(prev_active, data.dept_impacts, prev_ind if include_indicators else None)

    rel = {}
    if not active.empty:
        w = active["effective_weight"]
        rel = {"weighted_reliability": float((active["reliability"] * w).sum() / w.sum()),
               "status_counts": active["reliability_status"].value_counts().to_dict(),
               "share_verified_or_corroborated": float(
                   w[active["reliability_status"].isin(["verified", "corroborated"])].sum() / w.sum()),
               "n_low": int((active["reliability"] < config.LOW_RELIABILITY_WARNING).sum())}
    return Snapshot(end, start, weighted, active, ni, ci, ext_idx, category_breakdown(active), ind_now, dept,
                    dept_prev, history, prev, rel, bool(sources or categories or departments),
                    prev_active, prev_ind if include_indicators else prev_ind.iloc[0:0],
                    category_indices(active, ind_now if include_indicators else ind_now.iloc[0:0]),
                    category_indices(prev_active, prev_ind if include_indicators else prev_ind.iloc[0:0]))


def movement_by_category(snap: Snapshot) -> pd.DataFrame:
    """Сколько каждое из пяти направлений добавило или отняло у индекса за сутки.

    Изменение индекса раскладывается точно (movement_drivers на всех элементах), затем
    вклад новости делится между направлениями пропорционально α_c·R_ic, а вклад
    показателя целиком относится к его направлению. Сумма по направлениям = изменение.
    """
    items = movement_drivers(snap, top=10_000)
    if items.empty:
        return pd.DataFrame(columns=["category", "label", "delta"])
    ev = pd.concat([snap.active, snap.prev_events]).drop_duplicates("event_id").set_index("event_id")
    out = {c: 0.0 for c in config.CATEGORIES}
    for _, r in items.iterrows():
        if r["kind"] == "indicator":
            out[config.INDICATORS[r["id"]]["category"]] += r["delta"]
            continue
        e = ev.loc[r["id"]]
        w = {c: config.CATEGORY_WEIGHTS[c] * e[f"risk_{c}"] for c in config.CATEGORIES}
        tot = sum(w.values())
        for c in config.CATEGORIES:
            out[c] += r["delta"] * (w[c] / tot if tot > 0 else 1 / len(config.CATEGORIES))
    return pd.DataFrame([{"category": c, "label": config.CATEGORY_LABELS[c], "delta": v} for c, v in out.items()])


def movement_drivers(snap: Snapshot, top: int = 6) -> pd.DataFrame:
    """Exact decomposition of the day-over-day change of the combined index.

    I_t = Σ_j v_j w_j / Σ w_j. The change I_t − I_(t−1) is split into the change of
    each item's normalised contribution v_j w_j / Σw (news events and indicators).
    The listed deltas sum to the total change (rounding aside).
    """
    def shares(ev: pd.DataFrame, ind: pd.DataFrame) -> pd.Series:
        parts = {}
        if not ev.empty:
            for _, r in ev.iterrows():
                parts[("news", r["event_id"], r["title"])] = (r["impact"], r["effective_weight"])
        if not ind.empty:
            for _, r in ind.dropna(subset=["impact_score"]).iterrows():
                parts[("indicator", r["indicator_id"], r["name"])] = (r["impact_score"], r["effective_weight"])
        tot = sum(w for _, w in parts.values())
        return pd.Series({k: (v * w / tot if tot > 0 else 0.0) for k, (v, w) in parts.items()}, dtype=float)

    now, prev = shares(snap.active, snap.indicators), shares(snap.prev_events, snap.prev_indicators)
    if now.empty and prev.empty:
        return pd.DataFrame(columns=["kind", "id", "name", "delta"])
    df = pd.concat([now.rename("now"), prev.rename("prev")], axis=1).fillna(0.0)
    df["delta"] = df["now"] - df["prev"]
    df.index = pd.MultiIndex.from_tuples(df.index, names=["kind", "id", "name"])
    df = df.reset_index()
    return df.reindex(df["delta"].abs().sort_values(ascending=False).index).head(top)
