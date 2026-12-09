"""Обратная связь: оценки полезности новостей сотрудниками (0–5) и дообучение.

Шкала оценки (та же, что у сотрудников в дайджесте и дашборде):
  0 — не касается компании;
  1–2 — касается отрасли или региона в целом, прямого влияния на работу нет;
  3 — заметно влияет на одно или несколько подразделений, требует внимания;
  4 — серьёзно влияет на работу или затраты, нужна реакция руководства;
  5 — может остановить работу или изменить планы компании.
«Полезно» = оценка 3 и выше.

Прогноз системы по той же шкале (для сравнения и расчёта F1):
  0, если новость нерелевантна или не касается отдела, иначе
  round(clip(1 + 4 · M_ij · min(1, сила / 1,5), 1, 5)).

Дообучение: оценка 0 становится примером «не относится к компании», оценка
1+ — примером «относится»; эти примеры добавляются к обучающей выборке модели
релевантности (data/feedback_training.csv).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

import config
from database.db import insert_many, read_df, session

SCALE = {
    0: "не касается компании",
    1: "отрасль/регион в целом, без прямого влияния",
    2: "отрасль/регион в целом, без прямого влияния",
    3: "заметно влияет на отделы, требует внимания",
    4: "серьёзно влияет, нужна реакция руководства",
    5: "может остановить работу или изменить планы",
}


def predicted_usefulness(relevant: int, coefficient: float, magnitude: float) -> int:
    if not relevant or coefficient <= 0:
        return 0
    return int(round(float(np.clip(1 + 4 * coefficient * min(1.0, magnitude / 1.5), 1, 5))))


def week_start(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts).normalize()
    return t - pd.Timedelta(days=t.weekday())


def record(news_id: str, department_id: str, rating: int, user: str = "", comment: str = "",
           model_score: int | None = None, source: str = "user", created_at=None, db_path=None) -> None:
    if not 0 <= int(rating) <= 5:
        raise ValueError("оценка должна быть от 0 до 5")
    ts = pd.Timestamp(created_at) if created_at is not None else pd.Timestamp(datetime.now())
    with session(db_path) as conn:
        insert_many(conn, "feedback", [{
            "created_at": ts.isoformat(timespec="seconds"), "week_start": week_start(ts).date().isoformat(),
            "news_id": news_id, "department_id": department_id, "rating": int(rating),
            "model_score": None if model_score is None else int(model_score), "source": source,
            "user_name": user, "comment": comment}])


def load(db_path=None) -> pd.DataFrame:
    df = read_df("SELECT * FROM feedback ORDER BY created_at", db_path=db_path)
    if not df.empty:
        df["week_start"] = pd.to_datetime(df["week_start"])
        df["useful"] = (df["rating"] >= config.USEFUL_THRESHOLD).astype(int)
        df["pred_useful"] = (df["model_score"].fillna(0) >= config.USEFUL_THRESHOLD).astype(int)
    return df


def seed_demo_feedback(events: pd.DataFrame, dep: pd.DataFrame, db_path=None, seed: int = 11) -> int:
    """Демо-оценки для пустой базы, чтобы страница «Обратная связь» не была пустой.

    Помечаются source='demo'. Имитируют, что качество модели растёт по неделям
    (ошибка прогноза системы уменьшается после еженедельного дообучения)."""
    if not read_df("SELECT COUNT(*) n FROM feedback", db_path=db_path)["n"].iloc[0] == 0:
        return 0
    rng = np.random.default_rng(seed)
    m = dep.set_index(["news_id", "department_id"])["coefficient"].to_dict()
    ev = events.copy()
    ev["published_at"] = pd.to_datetime(ev["published_at"])
    rows = []
    weeks = sorted({week_start(d) for d in ev["published_at"]})
    for wi, w in enumerate(weeks):
        noise = max(0.35, 1.8 - 0.25 * wi)          # «модель учится»: ошибка уменьшается
        in_week = ev[(ev["published_at"] >= w) & (ev["published_at"] < w + pd.Timedelta(days=7))]
        for dept in config.PILOT_DEPARTMENTS:
            for _, e in in_week.iterrows():
                if rng.random() > 0.8:
                    continue
                coef = m.get((e["news_id"], dept), 0.0)
                if coef == 0 and rng.random() < 0.85:   # в дайджест отдела попадают в основном его новости
                    continue
                truth = predicted_usefulness(e["relevant"], coef, e["magnitude"])
                rating = int(np.clip(round(truth + rng.normal(0, 0.5)), 0, 5)) if e["relevant"] else int(rng.random() < 0.1)
                model = int(np.clip(round(truth + rng.normal(0, noise)), 0, 5))
                rows.append({"created_at": (e["published_at"] + pd.Timedelta(hours=9)).isoformat(),
                             "week_start": w.date().isoformat(), "news_id": e["news_id"], "department_id": dept,
                             "rating": rating, "model_score": model, "source": "demo",
                             "user_name": "ДЕМО-оценка", "comment": ""})
    with session(db_path) as conn:
        insert_many(conn, "feedback", rows)
    return len(rows)


def weekly_quality(fb: pd.DataFrame) -> pd.DataFrame:
    """F1 модели (прогноз «полезно» против оценки сотрудника) по неделям."""
    rows = []
    for w, g in fb.groupby("week_start"):
        g2 = g.dropna(subset=["model_score"])
        f1 = f1_score(g2["useful"], g2["pred_useful"], zero_division=0) if len(g2) and g2["useful"].sum() else np.nan
        rows.append({"week_start": w, "n": len(g), "useful_share": g["useful"].mean(), "f1": f1})
    return pd.DataFrame(rows)


def by_department_week(fb: pd.DataFrame) -> pd.DataFrame:
    g = fb.groupby(["department_id", "week_start"]).agg(n=("rating", "size"), useful_share=("useful", "mean"))
    return g.reset_index()


def not_useful_topics(fb: pd.DataFrame, events: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """Темы, которые сотрудники чаще отмечают как «не полезно» (оценка 0–2)."""
    from utils.labels import HORIZON

    if fb.empty:
        return pd.DataFrame(columns=["Тема", "Оценок", "Доля «не полезно»"])
    ev = events.drop_duplicates("news_id")[["news_id", "horizon", "relevant", "title"]]
    m = fb.merge(ev, on="news_id", how="left")
    m["Тема"] = np.where(m["relevant"] == 0, "не относится к компании (спорт, развлечения и т.п.)",
                         m["horizon"].map(lambda h: HORIZON.get(h, "другое")))
    g = m.groupby("Тема").agg(Оценок=("rating", "size"), not_useful=("useful", lambda s: 1 - s.mean()))
    g["Доля «не полезно»"] = g["not_useful"]
    return g.drop(columns="not_useful").sort_values("Доля «не полезно»", ascending=False).head(top).reset_index()


def export_training_examples(events: pd.DataFrame, db_path=None) -> int:
    """Превращает оценки сотрудников в примеры для дообучения модели релевантности."""
    fb = load(db_path)
    if fb.empty:
        return 0
    ev = events.drop_duplicates("news_id").set_index("news_id")
    agg = fb.groupby("news_id")["rating"].mean()
    rows = [{"text": f"{ev.at[n, 'title']} {ev.at[n, 'text']}", "relevant": int(r >= 0.5)}
            for n, r in agg.items() if n in ev.index]
    pd.DataFrame(rows).to_csv(config.FEEDBACK_TRAINING, index=False)
    return len(rows)
