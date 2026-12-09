"""Расписание работы системы.

* сбор данных и пересчёт — каждый день в 07:00 (Бишкек);
* дайджесты для руководства и пилотных отделов (email + Telegram) — в 08:00;
* срочные уведомления — проверка каждые N минут, отправляются сразу
  (одно и то же событие повторно не отправляется).
Время задаётся в settings.toml, раздел [расписание].

Запуск:  python scheduler.py            — работает постоянно
         python scheduler.py --once all — выполнить все задачи один раз (для cron / Планировщика Windows)
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime, timedelta, timezone

import pandas as pd

import config
from database.db import read_df

BISHKEK = timezone(timedelta(hours=6))


def job_collect() -> None:
    from analytics.pipeline import run_pipeline

    res = run_pipeline()
    print(f"[{datetime.now(BISHKEK):%H:%M}] сбор данных: {res['run_id']}, новостей {res['n_news']}")


def _snapshot():
    from analytics.snapshot import compute_snapshot, load_run

    data = load_run()
    end = pd.Timestamp(data.run["reference_date"])
    return data, compute_snapshot(data, end - pd.Timedelta(days=29), end)


def job_digest() -> None:
    from digest.digest_generator import build_digest, render_html, save_digest
    from notifications import email_service, telegram_service

    data, snap = _snapshot()
    for audience in [None] + list(config.PILOT_DEPARTMENTS):
        d = build_digest(snap, data, audience)
        html = render_html(d)
        save_digest(d, data.run["run_id"], html)
        recipients = config.EXECUTIVE_RECIPIENTS if audience is None else []
        email_service.send("executive_digest" if audience is None else f"department_digest:{audience}",
                           f"[Альянс Алтын] Дайджест — {d['audience_name']}", html, recipients, d["digest_id"])
        telegram_service.send(telegram_service.digest_text(d), kind="telegram_digest")
    print(f"[{datetime.now(BISHKEK):%H:%M}] дайджесты отправлены")


def job_alerts() -> None:
    from notifications import telegram_service
    from notifications.email_service import alert_candidates, send

    data, snap = _snapshot()
    sent = set(read_df("SELECT subject FROM notification_logs WHERE kind LIKE 'alert%'")["subject"])
    for a in alert_candidates(snap.active):
        subject = f"[Альянс Алтын] Срочно: {a['title']}"
        if subject in sent:
            continue
        send(f"alert_{a['kind']}", subject, f"<p>{a['title']}</p><p>Оценка {a['impact']:+.2f}</p>",
             config.EXECUTIVE_RECIPIENTS)
        telegram_service.send(telegram_service.alert_text(a), kind=f"alert_{a['kind']}")
    print(f"[{datetime.now(BISHKEK):%H:%M}] проверка срочных событий завершена")


def run_forever() -> None:
    done = set()
    last_alert = datetime.min.replace(tzinfo=BISHKEK)
    print("Расписание запущено. Ctrl+C — остановить.")
    while True:
        now = datetime.now(BISHKEK)
        hm, today = now.strftime("%H:%M"), now.date()
        if hm == config.SCHEDULE["collect"] and ("collect", today) not in done:
            job_collect(); done.add(("collect", today))
        if hm == config.SCHEDULE["digest"] and ("digest", today) not in done:
            job_digest(); done.add(("digest", today))
        if now - last_alert >= timedelta(minutes=config.SCHEDULE["alerts_every_min"]):
            job_alerts(); last_alert = now
        time.sleep(20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Расписание сбора данных и рассылок")
    ap.add_argument("--once", choices=["collect", "digest", "alerts", "all"], help="выполнить задачу один раз")
    a = ap.parse_args()
    if a.once:
        for name in (["collect", "digest", "alerts"] if a.once == "all" else [a.once]):
            {"collect": job_collect, "digest": job_digest, "alerts": job_alerts}[name]()
    else:
        run_forever()
