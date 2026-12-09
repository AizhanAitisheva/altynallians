"""Telegram-бот: короткий дайджест и срочные уведомления.

Настройка (в .env): TELEGRAM_BOT_TOKEN — токен от @BotFather,
TELEGRAM_CHAT_IDS — id чатов через запятую, TELEGRAM_TEST_MODE=false — чтобы
реально отправлять. В тестовом режиме текст сохраняется в data/outbox/*.txt.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import config
from database.db import insert_many, session
from utils.labels import ru_date, ru_num


def digest_text(d: dict, max_topics: int = 5) -> str:
    arrow = {1: "🔵", -1: "🔴", 0: "⚪"}
    lines = [f"<b>Альянс Алтын · внешняя обстановка</b>",
             f"{d['audience_name']} · {ru_date(d['period_end'])}",
             f"Индекс: <b>{ru_num(d['index_value'])}</b> — {d['status'].lower()}", ""]
    if d.get("contains_demo_data"):
        lines.insert(1, "⚠️ ДЕМО-ДАННЫЕ")
    for i, t in enumerate(d["topics"][:max_topics], 1):
        lines.append(f"{arrow.get(t['direction'], '⚪')} {i}. {t['title']} ({ru_num(t['impact'])})")
        lines.append(f"   → {t['action']}")
    lines += ["", f"Подробнее: {d['dashboard_url']}"]
    return "\n".join(lines)


def alert_text(alert: dict) -> str:
    head = "🔴 КРИТИЧЕСКОЕ СОБЫТИЕ" if alert["kind"] == "critical_negative" else "🔵 БОЛЬШАЯ ВОЗМОЖНОСТЬ"
    return f"<b>{head}</b>\n{alert['title']}\nОценка: {ru_num(alert['impact'])}\n{config.DASHBOARD_URL}"


def send(text: str, kind: str = "telegram_digest", chat_ids: list[str] | None = None, test_mode: bool | None = None,
         db_path=None) -> dict:
    cfg = config.TELEGRAM
    test = cfg["test_mode"] if test_mode is None else test_mode
    chats = chat_ids if chat_ids is not None else cfg["chat_ids"]
    status, detail = "preview", ""
    if test or not cfg["token"] or not chats:
        config.OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        import uuid

        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in kind)
        path = Path(config.OUTBOX_DIR) / f"{datetime.now():%Y%m%d-%H%M%S}-{safe}-{uuid.uuid4().hex[:4]}.txt"
        path.write_text(text, encoding="utf-8")
        detail = f"сохранено как {path.name}"
    else:
        import requests

        ok = 0
        for chat in chats:
            r = requests.post(f"https://api.telegram.org/bot{cfg['token']}/sendMessage",
                              data={"chat_id": chat, "text": text, "parse_mode": "HTML",
                                    "disable_web_page_preview": True}, timeout=15)
            ok += int(r.ok)
        status = "sent" if ok == len(chats) else "error"
        detail = f"доставлено в {ok} из {len(chats)} чатов"
    with session(db_path) as conn:
        insert_many(conn, "notification_logs", [{"created_at": datetime.now().isoformat(timespec="seconds"),
                                                 "kind": kind, "recipients": ", ".join(chats), "subject": text[:120],
                                                 "status": status, "detail": detail, "digest_id": None}])
    return {"status": status, "detail": detail}
