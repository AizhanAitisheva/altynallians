"""Русские подписи для интерфейса, дайджеста и пояснений.

Внутренние коды (например, "verified", "regulatory") остаются на английском —
это ключи в базе данных. Здесь только то, что видит пользователь.
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

MONTHS_GEN = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября",
              "октября", "ноября", "декабря"]

DIRECTION = {1: "Позитивное", -1: "Негативное", 0: "Нейтральное"}
DIRECTION_SHORT = {1: "плюс", -1: "минус", 0: "нейтрально"}

SCOPE = {"company": "компания (Джеруй)", "talas": "Таласская область", "national": "весь Кыргызстан",
         "regional": "регион (Центральная Азия)", "global": "мировой рынок", "industry": "горная отрасль в целом",
         "n/a": "—"}
HORIZON = {"regulatory": "законы и регулирование", "weather": "погода", "market": "рынок и цены",
           "technology": "технологии", "social": "общество и кадры", "ordinary": "обычная новость"}
SIGNIFICANCE = {"indirect": "косвенное", "industry": "на уровне отрасли", "one_department": "один отдел",
                "several_departments": "несколько отделов", "company_wide": "вся компания",
                "not relevant": "не относится к компании"}
NOVELTY = {"new": "новое событие", "update": "важное обновление", "repeat": "повтор уже известного"}
SOURCE_TYPE = {"official": "официальный госисточник", "international_media": "международные СМИ",
               "industry_high": "авторитетное отраслевое издание", "industry": "отраслевое издание",
               "national_media": "национальные СМИ", "industry_low": "отраслевое издание (низкий уровень)",
               "unverified": "непроверенный источник", "questionable": "сомнительный источник"}
DATA_STATUS = {"live": "Онлайн", "historical": "Архив", "demo": "Демо-данные", "missing": "Нет данных"}
LANG = {"ru": "RU", "en": "EN", "ky": "KG", "unknown": "—"}
ACCESS = {"documented": "подключение описано, готово", "no_feed": "нет открытой ленты", "demo": "демо",
          "not_checked": "не проверено"}


def ru_date(d, long: bool = False) -> str:
    if d is None or (isinstance(d, float) and np.isnan(d)) or pd.isna(d):
        return "—"
    d = pd.Timestamp(d)
    if long:
        return f"{d.day} {MONTHS_GEN[d.month - 1]} {d.year}"
    return d.strftime("%d.%m.%Y")


def ru_num(v, digits: int = 2, sign: bool = True) -> str:
    """Число в русском формате: запятая и настоящий минус."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    s = f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}"
    return s.replace("-", "−").replace(".", ",")


def reliability_word(r) -> str:
    if r is None or (isinstance(r, float) and not np.isfinite(r)):
        return "нет данных"
    return "высокая" if r >= 0.75 else "средняя" if r >= 0.55 else "низкая"


def change_words(delta) -> str:
    if delta is None or (isinstance(delta, float) and not np.isfinite(delta)):
        return "сравнить не с чем"
    if abs(delta) < 0.05:
        return "почти без изменений"
    return ("улучшение на " if delta > 0 else "ухудшение на ") + ru_num(abs(delta), 2, False)


def now_str(ts) -> str:
    ts = pd.Timestamp(ts) if not isinstance(ts, datetime) else ts
    return ts.strftime("%d.%m.%Y %H:%M")


__all__ = [n for n in dir() if not n.startswith("_")] + ["date"]
