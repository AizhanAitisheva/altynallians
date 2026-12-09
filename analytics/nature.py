"""Природа: прогноз погоды у Джеруя, перевалы, паводки и лавины, потерянные дни.

Правила простые и прозрачные (пороги — в settings.toml, раздел [природа]):
* день потенциально потерян, если ожидается снег ≥ порога, осадки ≥ порога,
  мороз ниже порога или дорога открыта меньше чем на N %;
* вероятность потери дня: снегопад 0,7 · сильные осадки 0,5 · сильный мороз 0,5 ·
  закрытая дорога 0,8 (берётся максимум из сработавших условий);
* ожидаемые потерянные дни = сумма вероятностей за 7 дней;
* лавинная опасность: снег за 3 дня ≥ 30 см — высокая, ≥ 15 см — средняя;
* паводковая опасность: тепло (t_max > 5 °C) и осадки ≥ 15 мм — средняя,
  ≥ 30 мм — высокая.
Это экспертные правила для MVP; их нужно сверить с данными о реальных простоях.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config

P_SNOW, P_RAIN, P_FROST, P_ROAD = 0.7, 0.5, 0.5, 0.8


def day_risks(forecast: pd.DataFrame, road_open_pct: float | None = None) -> pd.DataFrame:
    n = config.NATURE
    f = forecast.copy().sort_values("forecast_date").reset_index(drop=True)
    f["forecast_date"] = pd.to_datetime(f["forecast_date"])
    snow3 = f["snow_cm"].rolling(3, min_periods=1).sum()
    reasons, probs, aval, flood = [], [], [], []
    for i, r in f.iterrows():
        rs, p = [], 0.0
        if r["snow_cm"] >= n["snow_cm"]:
            rs.append(f"снег {r['snow_cm']:.0f} см"); p = max(p, P_SNOW)
        if r["precip_mm"] >= n["precip_mm"]:
            rs.append(f"осадки {r['precip_mm']:.0f} мм"); p = max(p, P_RAIN)
        if r["t_min"] <= n["frost_c"]:
            rs.append(f"мороз {r['t_min']:.0f} °C"); p = max(p, P_FROST)
        if i == 0 and road_open_pct is not None and road_open_pct < n["road_open_pct"]:
            rs.append(f"дорога открыта на {road_open_pct:.0f}%"); p = max(p, P_ROAD)
        reasons.append(", ".join(rs) or "—")
        probs.append(p)
        aval.append("высокая" if snow3[i] >= 30 else "средняя" if snow3[i] >= 15 else "низкая")
        flood.append("высокая" if (r["t_max"] > 5 and r["precip_mm"] >= 30) else
                     "средняя" if (r["t_max"] > 5 and r["precip_mm"] >= 15) else "низкая")
    f["loss_probability"] = probs
    f["loss_reasons"] = reasons
    f["avalanche"] = aval
    f["flood"] = flood
    f["snow_3d"] = snow3
    return f


def expected_lost_days(risks: pd.DataFrame) -> float:
    return float(risks["loss_probability"].sum()) if not risks.empty else 0.0


def _news_status(text: str) -> str:
    import re

    t = text.lower()
    if re.search(r"reopen|открыт для всех|восстановл|resumed", t):
        return "открыт (по новостям)"
    if re.search(r"closed|закрыт|halted", t):
        return "закрыт (по новостям)"
    if re.search(r"restrict|огранич|чектөө", t):
        return "ограничения (по новостям)"
    return "упоминается в новостях"


def passes_status(road_open_pct: float | None, risks: pd.DataFrame, road_news: pd.DataFrame,
                  as_of=None) -> pd.DataFrame:
    """Состояние дороги к руднику: по показателю «Проезд по дороге» и по свежим новостям о перевале.

    Статус перевала берётся только из новостей за последние 7 дней — без них показывается «нет свежих данных».
    """
    next_snow = risks["snow_cm"].head(3).max() if not risks.empty else 0
    outlook = ("высокий риск закрытия" if next_snow >= 20 else "возможны ограничения" if next_snow >= 8
               else "без существенных рисков")
    if road_open_pct is None or not np.isfinite(road_open_pct):
        road = "нет данных"
    else:
        road = (f"закрыта для грузовиков ({road_open_pct:.0f}% открыто)" if road_open_pct < 60 else
                f"ограничения ({road_open_pct:.0f}% открыто)" if road_open_pct < 95 else "открыта")
    rows = [{"Участок": "Дорога к руднику (показатель проезда)", "Сейчас": road, "Ближайшие 3 дня": outlook,
             "Источник": "показатель «Проезд по дороге к руднику»"}]
    otmok = road_news[road_news["title"].str.lower().str.contains("отмок|otmok|өтмөк|перевал|pass|mountain road|тоо жол",
                                                                   regex=True)] if not road_news.empty else road_news
    if as_of is not None and not otmok.empty:
        otmok = otmok[otmok["published_at"] >= pd.Timestamp(as_of) - pd.Timedelta(days=7)]
    if otmok.empty:
        rows.append({"Участок": "Перевал Отмок (трасса Бишкек – Талас)", "Сейчас": "нет свежих данных",
                     "Ближайшие 3 дня": outlook, "Источник": "—"})
    else:
        last = otmok.sort_values("published_at").iloc[-1]
        rows.append({"Участок": "Перевал Отмок (трасса Бишкек – Талас)", "Сейчас": _news_status(last["title"] + " " + last["text"]),
                     "Ближайшие 3 дня": outlook,
                     "Источник": f"{last['title']} ({last['published_at']:%d.%m})"})
    return pd.DataFrame(rows)
