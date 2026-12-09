"""Database schema (SQLite prototype, PostgreSQL-compatible design).

Raw collected data (news, indicator_history) is stored separately from
processed analytical results (analyzed_events, risk_scores, ...). Every
analytical row references an analysis_runs record holding the model version
and full parameter set, so any historical index value can be reproduced.
"""
from __future__ import annotations

from pathlib import Path

import config
from database.db import insert_many, session

SCHEMA = """
CREATE TABLE IF NOT EXISTS news_sources (
    source_id      TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    source_type    TEXT NOT NULL,
    reliability    REAL NOT NULL CHECK (reliability BETWEEN 0 AND 1),
    url            TEXT,
    connector      TEXT,
    access_status  TEXT,
    language       TEXT,
    is_demo        INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS news (
    news_id           TEXT PRIMARY KEY,
    title             TEXT NOT NULL,
    text              TEXT,
    source_id         TEXT NOT NULL REFERENCES news_sources(source_id),
    url               TEXT,
    published_at      DATE NOT NULL,
    collected_at      TIMESTAMP NOT NULL,
    language          TEXT,
    fingerprint       TEXT,
    data_status       TEXT NOT NULL,
    processing_status TEXT NOT NULL DEFAULT 'raw'
);
CREATE INDEX IF NOT EXISTS ix_news_published ON news(published_at);
CREATE INDEX IF NOT EXISTS ix_news_fingerprint ON news(fingerprint);

CREATE TABLE IF NOT EXISTS analysis_runs (
    run_id         TEXT PRIMARY KEY,
    started_at     TIMESTAMP NOT NULL,
    reference_date DATE NOT NULL,
    model_version  TEXT NOT NULL,
    parameters     TEXT NOT NULL,
    data_mode      TEXT NOT NULL,
    notes          TEXT
);

CREATE TABLE IF NOT EXISTS analyzed_events (
    event_id            TEXT PRIMARY KEY,
    news_id             TEXT NOT NULL REFERENCES news(news_id),
    run_id              TEXT NOT NULL REFERENCES analysis_runs(run_id),
    relevant            INTEGER NOT NULL,
    relevance_score     REAL, rule_score REAL, ml_score REAL,
    direction           INTEGER NOT NULL,
    direction_score     REAL,
    direction_note      TEXT,
    scope               TEXT,
    direct_coefficient  REAL,
    weighted_risk       REAL,
    magnitude           REAL,
    impact              REAL NOT NULL CHECK (impact BETWEEN -5 AND 5),
    source_reliability  REAL, significance REAL, significance_label TEXT,
    novelty             REAL, novelty_label TEXT, cluster_id TEXT,
    horizon             TEXT, half_life REAL, temporal_decay REAL,
    weight              REAL, dedup_factor REAL, overlap_factor REAL,
    effective_weight    REAL, contribution REAL,
    confirmation        REAL, completeness REAL, reliability REAL,
    reliability_status  TEXT,
    linked_indicator    TEXT,
    event_type          TEXT,
    explanation         TEXT,
    signals             TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_run ON analyzed_events(run_id);
CREATE INDEX IF NOT EXISTS ix_events_news ON analyzed_events(news_id);
CREATE INDEX IF NOT EXISTS ix_events_cluster ON analyzed_events(cluster_id);

CREATE TABLE IF NOT EXISTS risk_scores (
    event_id   TEXT NOT NULL REFERENCES analyzed_events(event_id) ON DELETE CASCADE,
    category   TEXT NOT NULL,
    score      REAL NOT NULL CHECK (score BETWEEN 0 AND 5),
    terms      TEXT,
    PRIMARY KEY (event_id, category)
);

CREATE TABLE IF NOT EXISTS departments (
    department_id TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    description   TEXT,
    sort_order    INTEGER
);

CREATE TABLE IF NOT EXISTS department_impacts (
    event_id      TEXT NOT NULL REFERENCES analyzed_events(event_id) ON DELETE CASCADE,
    department_id TEXT NOT NULL REFERENCES departments(department_id),
    coefficient   REAL NOT NULL CHECK (coefficient BETWEEN 0 AND 1),
    explanation   TEXT,
    PRIMARY KEY (event_id, department_id)
);
CREATE INDEX IF NOT EXISTS ix_depimp_dept ON department_impacts(department_id);

CREATE TABLE IF NOT EXISTS external_indicators (
    indicator_id   TEXT PRIMARY KEY,
    name           TEXT NOT NULL,
    unit           TEXT,
    source         TEXT,
    direction      TEXT,
    weight         REAL,
    current_value  REAL,
    previous_value REAL,
    current_date   DATE,
    baseline_mean  REAL,
    baseline_std   REAL,
    z_score        REAL,
    impact_score   REAL,
    data_status    TEXT,
    quality_note   TEXT,
    run_id         TEXT REFERENCES analysis_runs(run_id)
);

CREATE TABLE IF NOT EXISTS indicator_history (
    indicator_id TEXT NOT NULL,
    obs_date     DATE NOT NULL,
    value        REAL,
    source       TEXT,
    data_status  TEXT NOT NULL,
    PRIMARY KEY (indicator_id, obs_date)
);
CREATE INDEX IF NOT EXISTS ix_indhist_date ON indicator_history(obs_date);

CREATE TABLE IF NOT EXISTS company_index_history (
    run_id        TEXT NOT NULL REFERENCES analysis_runs(run_id),
    index_date    DATE NOT NULL,
    news_index    REAL, external_index REAL, combined_index REAL,
    news_weight   REAL, external_weight REAL,
    n_events      INTEGER,
    economic REAL, political REAL, social REAL, technological REAL, natural REAL,
    status        TEXT,
    PRIMARY KEY (run_id, index_date)
);

CREATE TABLE IF NOT EXISTS department_index_history (
    run_id        TEXT NOT NULL REFERENCES analysis_runs(run_id),
    index_date    DATE NOT NULL,
    department_id TEXT NOT NULL REFERENCES departments(department_id),
    index_value   REAL,
    evidence      REAL,
    n_events      INTEGER,
    status        TEXT,
    PRIMARY KEY (run_id, index_date, department_id)
);

CREATE TABLE IF NOT EXISTS forecasts (
    run_id        TEXT NOT NULL REFERENCES analysis_runs(run_id),
    method        TEXT NOT NULL,
    target_date   DATE NOT NULL,
    value         REAL,
    lower         REAL,
    upper         REAL,
    label         TEXT,
    PRIMARY KEY (run_id, method, target_date)
);

CREATE TABLE IF NOT EXISTS model_validation_results (
    run_id     TEXT NOT NULL REFERENCES analysis_runs(run_id),
    model      TEXT NOT NULL,
    metric     TEXT NOT NULL,
    value      REAL,
    n_samples  INTEGER,
    note       TEXT,
    PRIMARY KEY (run_id, model, metric)
);

CREATE TABLE IF NOT EXISTS digest_reports (
    digest_id    TEXT PRIMARY KEY,
    run_id       TEXT REFERENCES analysis_runs(run_id),
    created_at   TIMESTAMP NOT NULL,
    audience     TEXT NOT NULL,
    period_start DATE, period_end DATE,
    index_value  REAL,
    html         TEXT,
    payload      TEXT
);

CREATE TABLE IF NOT EXISTS social_posts (
    post_id      TEXT PRIMARY KEY,
    published_at DATE NOT NULL,
    platform     TEXT,
    text         TEXT NOT NULL,
    url          TEXT,
    data_status  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_social_date ON social_posts(published_at);

CREATE TABLE IF NOT EXISTS weather_forecast (
    forecast_date DATE PRIMARY KEY,
    t_max REAL, t_min REAL, precip_mm REAL, snow_cm REAL, wind_ms REAL,
    source TEXT, data_status TEXT NOT NULL, fetched_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS feedback (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TIMESTAMP NOT NULL,
    week_start    DATE NOT NULL,
    news_id       TEXT NOT NULL,
    department_id TEXT,
    rating        INTEGER NOT NULL CHECK (rating BETWEEN 0 AND 5),
    model_score   INTEGER,
    source        TEXT NOT NULL,
    user_name     TEXT,
    comment       TEXT
);
CREATE INDEX IF NOT EXISTS ix_feedback_week ON feedback(week_start);

CREATE TABLE IF NOT EXISTS notification_logs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TIMESTAMP NOT NULL,
    kind        TEXT NOT NULL,
    recipients  TEXT,
    subject     TEXT,
    status      TEXT NOT NULL,
    detail      TEXT,
    digest_id   TEXT REFERENCES digest_reports(digest_id)
);
"""

ANALYTICAL_TABLES = [
    "risk_scores", "department_impacts", "analyzed_events", "external_indicators",
    "company_index_history", "department_index_history", "forecasts",
    "model_validation_results",
]


def init_db(db_path: Path | str | None = None) -> None:
    with session(db_path) as conn:
        conn.executescript(SCHEMA)
        existing = {r[0] for r in conn.execute("SELECT department_id FROM departments")}
        rows = [
            {"department_id": k, "name": v["name"], "description": v["description"], "sort_order": i + 1}
            for i, (k, v) in enumerate(config.DEPARTMENTS.items()) if k not in existing
        ]
        insert_many(conn, "departments", rows)
        from collectors.source_registry import SOURCES  # local import avoids a cycle

        have = {r[0] for r in conn.execute("SELECT source_id FROM news_sources")}
        insert_many(conn, "news_sources", [s.model_dump() for s in SOURCES if s.source_id not in have])


def reset_db(db_path: Path | str | None = None) -> None:
    path = Path(db_path or config.DB_PATH)
    if path.exists():
        path.unlink()
    init_db(path)


if __name__ == "__main__":
    init_db()
    print(f"Database initialised at {config.DB_PATH}")
