"""News collection.

* demo   : loads data/sample_news.csv (clearly labelled DEMO DATA)
* live   : iterates over registry sources with an implemented connector
           (currently RSS via feedparser) and returns what was reachable.
A failing source never stops the pipeline: its error is reported back so the
dashboard can show which sources were unavailable.
"""
from __future__ import annotations

import hashlib
from datetime import date, datetime
from typing import Callable

import pandas as pd

import config
from collectors.source_registry import SOURCES, NewsSource
from processing.cleaner import clean_text
from processing.language_detection import detect_language

USER_AGENT = "AllianceAltyn-ImpactIntelligence/1.0 (+research prototype)"


def load_demo_news(path=None) -> pd.DataFrame:
    df = pd.read_csv(path or config.SAMPLE_NEWS)
    df["collected_at"] = datetime.now().isoformat(timespec="seconds")
    df["data_status"] = "demo"
    return df


def _rss_connector(source: NewsSource, timeout: int = 10) -> list[dict]:
    import feedparser
    import requests

    resp = requests.get(source.url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    feed = feedparser.parse(resp.content)
    items = []
    for e in feed.entries:
        title = clean_text(e.get("title", ""))
        if not title:
            continue
        summary = clean_text(e.get("summary", "") or e.get("description", ""))
        link = e.get("link", "")
        pub = e.get("published_parsed") or e.get("updated_parsed")
        pub_date = date(*pub[:3]) if pub else date.today()
        nid = "LIVE-" + hashlib.sha1((link or title).encode("utf-8")).hexdigest()[:12]
        items.append({"news_id": nid, "published_at": pub_date.isoformat(), "source_id": source.source_id,
                      "title": title, "text": summary, "url": link, "data_status": "live",
                      "collected_at": datetime.now().isoformat(timespec="seconds"),
                      "language": detect_language(f"{title} {summary}")})
    return items


CONNECTORS: dict[str, Callable[[NewsSource], list[dict]]] = {"rss": _rss_connector}


def collect_live_news() -> tuple[pd.DataFrame, list[dict]]:
    rows, report = [], []
    for src in SOURCES:
        fn = CONNECTORS.get(src.connector)
        if fn is None or src.is_demo:
            continue
        try:
            items = fn(src)
            rows.extend(items)
            report.append({"source": src.name, "status": "ok", "items": len(items)})
        except Exception as exc:  # network, parsing, HTTP errors
            report.append({"source": src.name, "status": "unavailable", "items": 0, "error": str(exc)[:200]})
    return pd.DataFrame(rows), report


def collect_news(mode: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    mode = (mode or config.DATA_MODE).lower()
    demo = load_demo_news()
    if mode != "live":
        return demo, [{"source": "Demonstration dataset", "status": "demo", "items": len(demo)}]
    live, report = collect_live_news()
    if live.empty:
        report.append({"source": "Demonstration dataset", "status": "fallback", "items": len(demo)})
        return demo, report
    return live, report
