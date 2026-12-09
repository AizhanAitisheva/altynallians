"""Трекер законов и проектов для страницы «Политика и право».

Новости о законах группируются в «инициативы» по теме. Для каждой инициативы
определяется последняя известная стадия, примерная вероятность принятия,
ожидаемый эффект для компании и срок вступления в силу.

Вероятность принятия — ЭКСПЕРТНАЯ оценка по стадии (не статистика):
обсуждение проекта 40 %, внесён / одобрен правительством 55 %, первое чтение
70 %, второе чтение 80 %, принят парламентом 95 %, подписан / утверждён 100 %.
Её нужно откалибровать на истории законопроектов Кыргызстана.
"""
from __future__ import annotations

import re

import pandas as pd

from processing.cleaner import normalize_for_matching

STAGES = [  # (код, подпись, порядок, вероятность)
    ("draft", "Проект на обсуждении", 1, 0.40),
    ("submitted", "Внесён / одобрен правительством", 2, 0.55),
    ("reading1", "Первое чтение", 3, 0.70),
    ("reading2", "Второе чтение", 4, 0.80),
    ("adopted", "Принят парламентом", 5, 0.95),
    ("signed", "Подписан / утверждён", 6, 1.00),
    ("in_force", "Действует (решение правительства)", 6, 1.00),
    ("denied", "Официально опровергнуто", 6, 0.0),
]
STAGE = {c: (lbl, order, prob) for c, lbl, order, prob in STAGES}
PIPELINE_LABEL = "Внесён → 1-е чтение → 2-е чтение → принят → подписан"

STAGE_PATTERNS = [
    ("denied", r"(опроверг|denied)"),
    ("in_force", r"(introduced a temporary restriction|ввел[оа]? временное|вступил[аио]? в силу|came into force)"),
    ("signed", r"(подписал|signed|утвердил[оа]?|утверждён|approved an increase|approves increase|approved the increase)"),
    ("adopted", r"(third reading|третьем чтении|adopts law|adopted in the|принял закон)"),
    ("reading2", r"(second reading|втором чтении)"),
    ("reading1", r"(first reading|первом чтении)"),
    ("submitted", r"(одобрил законопроект|направлен в жогорку кенеш|внес[её]н|submitted|introduced)"),
    ("draft", r"(draft|проект|предлож|сунуштады|proposed|pending new certification rules)"),
]

TOPICS = [  # (ключ, название инициативы, шаблон)
    ("royalty", "Повышение ставки роялти на золото", r"(royalt|роялти)"),
    ("power_tariff", "Повышение тарифов на электроэнергию для промышленности", r"(tariff|тариф)"),
    ("explosives", "Ограничение импорта промышленных взрывчатых веществ", r"explosive"),
    ("tailings", "Ужесточение проверок хвостохранилищ", r"tailings"),
    ("eco_requirements", "Новые экологические требования для горных компаний", r"(экологиялык талаптар|environmental requirements)"),
    ("customs_kz", "Упрощение таможенных процедур с Казахстаном", r"(customs|тамож)"),
    ("grid_programme", "Программа модернизации электросетей Таласской области", r"(модернизац|modernization)"),
    ("licences", "Лицензии золотодобывающих компаний", r"(licen|лиценз)"),
]

MONTHS = {"january": 1, "январ": 1, "february": 2, "феврал": 2, "march": 3, "март": 3, "april": 4, "апрел": 4,
          "may": 5, "мая": 5, "june": 6, "июн": 6, "july": 7, "июл": 7, "august": 8, "август": 8,
          "september": 9, "сентябр": 9, "october": 10, "октябр": 10, "november": 11, "ноябр": 11,
          "december": 12, "декабр": 12}


def detect_stage(text: str) -> str | None:
    t = normalize_for_matching(text)
    for code, pat in STAGE_PATTERNS:
        if re.search(pat, t):
            return code
    return None


def detect_topic(text: str) -> tuple[str, str] | None:
    t = normalize_for_matching(text)
    for key, name, pat in TOPICS:
        if re.search(pat, t):
            return key, name
    return None


def effective_date(text: str, published) -> str:
    """Ищет «с 1 января» / «from January 1» и возвращает ближайшую будущую дату."""
    t = normalize_for_matching(text)
    m = re.search(r"(?:с|from)\s+(\d{1,2})\s+([а-яa-z]+)", t) or re.search(r"(?:from)\s+([a-z]+)\s+(\d{1,2})", t)
    if not m:
        return "не указан"
    a, b = m.group(1), m.group(2)
    day, word = (int(a), b) if a.isdigit() else (int(b), a)
    month = next((v for k, v in MONTHS.items() if word.startswith(k)), None)
    if not month:
        return "не указан"
    pub = pd.Timestamp(published)
    year = pub.year if (month, day) > (pub.month, pub.day) else pub.year + 1
    return f"{day:02d}.{month:02d}.{year}"


def build_tracker(events: pd.DataFrame) -> pd.DataFrame:
    """events: relevant events with title, text, published_at, impact, direction, reliability_status, url."""
    rows = []
    for _, e in events.iterrows():
        text = f"{e['title']} {e['text']}"
        topic = detect_topic(text)
        stage = detect_stage(text)
        if topic is None or stage is None:
            continue
        rows.append({"key": topic[0], "name": topic[1], "stage": stage, "order": STAGE[stage][1],
                     "published_at": e["published_at"], "impact": e["impact"], "direction": e["direction"],
                     "title": e["title"], "url": e["url"], "reliability_status": e["reliability_status"],
                     "deadline": effective_date(text, e["published_at"]), "event_id": e["event_id"]})
    if not rows:
        return pd.DataFrame(columns=["name", "stage_label", "probability", "effect", "deadline", "last_news",
                                     "url", "n_news", "impact", "direction", "history"])
    df = pd.DataFrame(rows).sort_values(["published_at", "order"])
    out = []
    for key, g in df.groupby("key", sort=False):
        latest = g.sort_values("published_at").iloc[-1]
        # текущая стадия = самая продвинутая из известных; свежее опровержение важнее всего
        cur = latest if latest["stage"] in ("denied", "in_force") else g[g["stage"] != "denied"].sort_values(
            ["order", "published_at"]).iloc[-1]
        lbl, _, prob = STAGE[cur["stage"]]
        deadline = next((d for d in g.sort_values("published_at", ascending=False)["deadline"] if d != "не указан"),
                         "не указан")
        imp = float(g.loc[g["impact"].abs().idxmax(), "impact"])
        out.append({"name": g["name"].iloc[0], "stage": cur["stage"], "stage_label": lbl, "probability": prob,
                    "effect": imp, "direction": int(1 if imp > 0 else -1 if imp < 0 else 0), "deadline": deadline,
                    "last_news": f"{latest['title']} ({latest['published_at']:%d.%m.%Y})", "url": latest["url"],
                    "n_news": len(g),
                    "history": " → ".join(f"{STAGE[s][0]} ({d:%d.%m})" for s, d in
                                          zip(g["stage"], g["published_at"]))})
    res = pd.DataFrame(out)
    res["_rank"] = res["effect"].abs() * res["probability"].clip(lower=0.2)
    return res.sort_values("_rank", ascending=False).drop(columns="_rank").reset_index(drop=True)
