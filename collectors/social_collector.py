"""Сбор упоминаний компании из публичных аккаунтов соцсетей Таласа.

Демо-режим: data/sample_social.csv (вымышленные посты, помечены ДЕМО).
Онлайн-режим: публичные Telegram-каналы через веб-превью t.me/s/<канал>
(список задаётся в переменной окружения SOCIAL_TELEGRAM_CHANNELS через запятую).
Берутся только публикации, где упоминается компания или рудник. Перед
подключением проверьте, что правила площадки разрешают такой сбор.
Facebook и Instagram требуют официального API с ключом — в MVP не подключены.
"""
from __future__ import annotations

import hashlib
import os
import re
from datetime import date

import pandas as pd

import config

COMPANY_PATTERN = re.compile(r"(альянс алтын|alliance altyn|джеру|jeruy|рудник|кен ишканасы|алтын кен)", re.I)


def load_demo_social(path=None) -> pd.DataFrame:
    return pd.read_csv(path or config.SAMPLE_SOCIAL)


def fetch_telegram_channel(channel: str, timeout: int = 10) -> list[dict]:
    import requests
    from bs4 import BeautifulSoup

    resp = requests.get(f"https://t.me/s/{channel}", timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    rows = []
    for msg in soup.select(".tgme_widget_message"):
        txt_el = msg.select_one(".tgme_widget_message_text")
        time_el = msg.select_one("time")
        if not txt_el:
            continue
        text = txt_el.get_text(" ", strip=True)
        if not COMPANY_PATTERN.search(text):
            continue
        d = pd.to_datetime(time_el["datetime"]).date() if time_el and time_el.has_attr("datetime") else date.today()
        link = msg.get("data-post", "")
        rows.append({"post_id": "TG-" + hashlib.sha1((link or text).encode()).hexdigest()[:12],
                     "published_at": d.isoformat(), "platform": f"Telegram · {channel}", "text": text,
                     "url": f"https://t.me/{link}" if link else "", "data_status": "live"})
    return rows


def collect_social(mode: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    mode = (mode or config.DATA_MODE).lower()
    demo = load_demo_social()
    if mode != "live":
        return demo, [{"source": "Демо-публикации соцсетей", "status": "demo", "items": len(demo)}]
    channels = [c.strip() for c in os.getenv("SOCIAL_TELEGRAM_CHANNELS", "").split(",") if c.strip()]
    rows, report = [], []
    for ch in channels:
        try:
            items = fetch_telegram_channel(ch)
            rows += items
            report.append({"source": f"Telegram · {ch}", "status": "ok", "items": len(items)})
        except Exception as exc:
            report.append({"source": f"Telegram · {ch}", "status": "unavailable", "items": 0, "error": str(exc)[:200]})
    if not rows:
        report.append({"source": "Демо-публикации соцсетей", "status": "fallback", "items": len(demo)})
        return demo, report
    return pd.DataFrame(rows), report
