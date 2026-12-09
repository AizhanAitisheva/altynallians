"""Registry of news and data sources.

Adding a source = adding one NewsSource entry (plus, for a new protocol, a
connector function in news_collector.CONNECTORS). The analytical engine never
needs to change.

access_status documents what was actually verified while building the
prototype (December 2026). The build environment had no direct internet
access, so feeds were checked through public listings/documentation only:
  * "documented"  - endpoint documented by the publisher or a third-party
                    directory; connector implemented, not exercised live here.
  * "no_feed"     - no public RSS/API found; would require a permitted scraper
                    or a manual/partner feed.
Demo sources are generic, clearly labelled placeholders. They deliberately do
NOT carry the names of real outlets, so that demonstration texts are never
attributed to a real organisation.
"""
from __future__ import annotations

import config
from database.models import NewsSource

Q = config.SOURCE_RELIABILITY

SOURCES: list[NewsSource] = [
    # ---------------- real sources (used only in live mode) ----------------
    NewsSource(source_id="nbkr", name="Национальный банк КР (курсы валют)", source_type="official",
               reliability=Q["official"], url="https://www.nbkr.kg/XML/daily.xml", connector="xml",
               access_status="documented", language="ru"),
    NewsSource(source_id="open_meteo", name="Open-Meteo (погода)", source_type="international_media",
               reliability=0.85, url="https://api.open-meteo.com/v1/forecast", connector="api",
               access_status="documented", language="en"),
    NewsSource(source_id="kloop", name="Kloop.kg", source_type="national_media",
               reliability=Q["national_media"], url="https://kloop.kg/feed", connector="rss",
               access_status="documented", language="ru"),
    NewsSource(source_id="knews", name="K-News", source_type="national_media",
               reliability=Q["national_media"], url="https://knews.kg/feed", connector="rss",
               access_status="documented", language="ru"),
    NewsSource(source_id="vb", name="Вечерний Бишкек", source_type="national_media",
               reliability=Q["national_media"], url="https://www.vb.kg/?rss", connector="rss",
               access_status="documented", language="ru"),
    NewsSource(source_id="sputnik_kg", name="Sputnik Кыргызстан", source_type="national_media",
               reliability=0.65, url="https://ru.sputnik.kg/export/rss2/archive/index.xml", connector="rss",
               access_status="documented", language="ru"),
    NewsSource(source_id="24kg", name="24.kg", source_type="national_media",
               reliability=Q["national_media"], url="https://24.kg", connector="none",
               access_status="no_feed", language="ru"),
    NewsSource(source_id="akipress", name="AKIpress", source_type="national_media",
               reliability=Q["national_media"], url="https://akipress.com", connector="none",
               access_status="no_feed", language="en"),
    NewsSource(source_id="cabinet", name="Кабинет министров КР", source_type="official",
               reliability=Q["official"], url="https://www.gov.kg", connector="none",
               access_status="no_feed", language="ru"),
    NewsSource(source_id="wgc", name="Всемирный совет по золоту (WGC)", source_type="industry_high",
               reliability=Q["industry_high"], url="https://www.gold.org", connector="none",
               access_status="no_feed", language="en"),
    # ---------------- demonstration sources (DEMO DATA) ----------------
    NewsSource(source_id="demo_official", name="ДЕМО · Официальный госисточник", source_type="official",
               reliability=Q["official"], url="", connector="demo", access_status="demo", is_demo=True),
    NewsSource(source_id="demo_central_bank", name="ДЕМО · Сообщение Нацбанка", source_type="official",
               reliability=Q["official"], url="", connector="demo", access_status="demo", is_demo=True),
    NewsSource(source_id="demo_wire", name="ДЕМО · Международное информагентство", source_type="international_media",
               reliability=Q["international_media"], url="", connector="demo", access_status="demo",
               language="en", is_demo=True),
    NewsSource(source_id="demo_national", name="ДЕМО · Кыргызское информагентство А", source_type="national_media",
               reliability=Q["national_media"], url="", connector="demo", access_status="demo", is_demo=True),
    NewsSource(source_id="demo_national_b", name="ДЕМО · Кыргызское информагентство Б", source_type="national_media",
               reliability=Q["national_media"], url="", connector="demo", access_status="demo", is_demo=True),
    NewsSource(source_id="demo_industry", name="ДЕМО · Отраслевое горное издание", source_type="industry",
               reliability=Q["industry"], url="", connector="demo", access_status="demo", language="en",
               is_demo=True),
    NewsSource(source_id="demo_telegram", name="ДЕМО · Непроверенный Telegram-канал", source_type="unverified",
               reliability=Q["unverified"], url="", connector="demo", access_status="demo", is_demo=True),
    NewsSource(source_id="demo_forum", name="ДЕМО · Анонимный пост на форуме", source_type="questionable",
               reliability=Q["questionable"], url="", connector="demo", access_status="demo", is_demo=True),
]

SOURCE_BY_ID = {s.source_id: s for s in SOURCES}


def reliability_of(source_id: str) -> float:
    src = SOURCE_BY_ID.get(source_id)
    return src.reliability if src else Q["unverified"]
