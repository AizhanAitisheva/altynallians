"""Социум: упоминания компании в СМИ и соцсетях Таласа.

* тон публикации (негатив / нейтрально / позитив) — по словарю, с точки
  зрения отношения к компании;
* тема публикации — по ключевым словам;
* «коридор нормы» числа упоминаний: среднее ± k·σ за предыдущие N дней
  (без текущего дня). День выше коридора подсвечивается как всплеск.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config
from processing.cleaner import normalize_for_matching

NEG = [r"требу", r"недовол", r"жалу", r"протест", r"митинг", r"перекры", r"разбил", r"загрязн", r"переживают",
       r"пробк", r"не взяли", r"ничего не сделали", r"задержк", r"талап кыл", r"митингге", r"правда\?"]
POS = [r"спасибо", r"рахмат", r"ыраазы", r"помог", r"построил", r"курулду", r"отремонтир", r"оңдолду", r"рады",
       r"хорошая новость", r"нарушений нет", r"посадил", r"подняли зарплат", r"берут местных", r"жумушка алды"]
TOPICS = {
    "трудоустройство": [r"работ", r"ваканс", r"набор", r"местных", r"жумуш", r"взяли"],
    "дороги и транспорт": [r"дорог", r"трасс", r"жол", r"грузовик", r"большегруз", r"автобус", r"колонн"],
    "экология": [r"вод[аеуы]", r"загрязн", r"эколог", r"пастбищ", r"деревья", r"субботник"],
    "социальные проекты": [r"спортзал", r"спорт зал", r"больниц", r"детсад", r"школ", r"мектеп"],
    "зарплаты и условия": [r"зарплат", r"платят", r"вахтов", r"работники"],
    "протесты": [r"протест", r"митинг", r"перекры", r"митингге"],
}


def classify_post(text: str) -> tuple[int, str]:
    t = normalize_for_matching(text)
    neg = sum(1 for p in NEG if re.search(p, t))
    pos = sum(1 for p in POS if re.search(p, t))
    tone = 1 if pos > neg else -1 if neg > pos else 0
    scores = {k: sum(1 for p in pats if re.search(p, t)) for k, pats in TOPICS.items()}
    topic = max(scores, key=scores.get) if max(scores.values()) > 0 else "другое"
    if scores.get("протесты", 0) > 0:
        topic = "протесты"
    return tone, topic


def analyze_posts(posts: pd.DataFrame) -> pd.DataFrame:
    out = posts.copy()
    res = [classify_post(t) for t in out["text"]]
    out["tone"] = [r[0] for r in res]
    out["topic"] = [r[1] for r in res]
    out["published_at"] = pd.to_datetime(out["published_at"])
    return out


def daily_stats(posts: pd.DataFrame, start=None, end=None, baseline_days: int | None = None,
                sigma: float | None = None) -> pd.DataFrame:
    """Число упоминаний и доля негатива по дням + коридор нормы."""
    baseline_days = baseline_days or config.SOCIAL["baseline_days"]
    sigma = sigma or config.SOCIAL["band_sigma"]
    if posts.empty:
        return pd.DataFrame(columns=["date", "mentions", "negative", "neg_share", "norm", "upper", "lower", "spike"])
    p = posts.copy()
    p["date"] = p["published_at"].dt.normalize()
    lo = p["date"].min() if start is None else min(p["date"].min(), pd.Timestamp(start))
    hi = p["date"].max() if end is None else pd.Timestamp(end)
    idx = pd.date_range(lo, hi, freq="D")
    g = p.groupby("date").agg(mentions=("post_id", "count"), negative=("tone", lambda s: int((s < 0).sum())))
    g = g.reindex(idx, fill_value=0)
    g.index.name = "date"
    prev = g["mentions"].shift(1)
    g["norm"] = prev.rolling(baseline_days, min_periods=7).mean()
    sd = prev.rolling(baseline_days, min_periods=7).std(ddof=1)
    g["upper"] = g["norm"] + sigma * sd
    g["lower"] = (g["norm"] - sigma * sd).clip(lower=0)
    g["neg_share"] = np.where(g["mentions"] > 0, g["negative"] / g["mentions"].replace(0, np.nan), np.nan)
    g["spike"] = g["upper"].notna() & (g["mentions"] > g["upper"])
    g = g.reset_index()
    if start is not None:
        g = g[g["date"] >= pd.Timestamp(start)]
    return g


def tension_summary(stats: pd.DataFrame, posts_period: pd.DataFrame) -> dict:
    """Короткий ответ на вопрос «растёт ли напряжённость вокруг рудника?»."""
    if stats.empty:
        return {"level": "нет данных", "text": "Нет публикаций за выбранный период.", "tone": "neutral"}
    last7 = stats.tail(7)
    prev = stats.iloc[-14:-7] if len(stats) >= 14 else stats.iloc[: max(0, len(stats) - 7)]
    neg7 = last7["negative"].sum() / max(1, last7["mentions"].sum())
    negp = prev["negative"].sum() / max(1, prev["mentions"].sum()) if len(prev) else np.nan
    spikes = int(last7["spike"].sum())
    growing = (np.isfinite(negp) and neg7 > negp + 0.1) or spikes > 0
    if spikes and neg7 >= 0.5:
        level, tone = "высокая", "negative"
    elif growing:
        level, tone = "растёт", "negative"
    elif neg7 < 0.25:
        level, tone = "низкая", "positive"
    else:
        level, tone = "обычная", "neutral"
    text = (f"За последние 7 дней: {int(last7['mentions'].sum())} упоминаний, негативных {neg7 * 100:.0f}%"
            + (f" (неделей раньше {negp * 100:.0f}%)" if np.isfinite(negp) else "")
            + (f"; дней со всплеском упоминаний: {spikes}" if spikes else "; всплесков нет") + ".")
    return {"level": level, "text": text, "tone": tone, "neg_share_7d": neg7, "spikes_7d": spikes}
