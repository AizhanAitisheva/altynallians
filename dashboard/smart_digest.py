"""Страница 6 — Дайджест: краткий отчёт для руководства и для каждого отдела."""
from __future__ import annotations

import streamlit as st

import config
from database.db import read_df
from digest.digest_generator import build_digest, render_html, render_pdf, save_digest
from notifications.email_service import alert_candidates, send
from utils.formatting import hint, section
from utils.helpers import PageContext
from utils.labels import ru_date, ru_num

KIND = {"executive_digest": "дайджест для руководства", "telegram_digest": "дайджест в Telegram", "critical_negative": "критическое событие",
        "significant_positive": "большая возможность"}
STATUS = {"preview": "превью (не отправлено)", "sent": "отправлено", "error": "ошибка"}


def render(ctx: PageContext) -> None:
    data, snap = ctx.data, ctx.snap
    st.markdown(hint("Готовый короткий отчёт: что произошло, чем это важно, кого касается и что сделать. "
                     "До 7 главных тем. Можно скачать или отправить по почте."), unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    order = ["executive"] + config.PILOT_DEPARTMENTS + [d for d in config.DEPARTMENT_ORDER if d not in config.PILOT_DEPARTMENTS]
    audience = c1.selectbox("Для кого", order,
                            format_func=lambda a: "Руководство компании (общий)" if a == "executive"
                            else ("★ " if a in config.PILOT_DEPARTMENTS else "") + f"Отдел: {config.DEPARTMENTS[a]['name']}")
    view = c2.radio("Вид", ["Как документ", "По пунктам"], horizontal=True)
    d = build_digest(snap, data, None if audience == "executive" else audience)
    html_text = render_html(d)

    b1, b2, b3, b4, b5 = st.columns(5)
    b1.download_button("⬇ Скачать HTML", html_text.encode("utf-8"),
                       file_name=f"digest_{d['audience']}_{d['period_end']}.html", mime="text/html", width="stretch")
    try:
        b2.download_button("⬇ Скачать PDF", render_pdf(d), file_name=f"digest_{d['audience']}_{d['period_end']}.pdf",
                           mime="application/pdf", width="stretch")
    except Exception as exc:  # pragma: no cover
        b2.caption(f"PDF недоступен: {exc}")
    if b3.button("💾 Сохранить в архив", width="stretch"):
        save_digest(d, data.run["run_id"], html_text)
        st.success("Дайджест сохранён в архив.")
    test = config.SMTP["test_mode"] or not config.SMTP["host"]
    if b4.button("✉ Подготовить письмо" if test else "✉ Отправить по почте", width="stretch"):
        save_digest(d, data.run["run_id"], html_text)
        recipients = config.EXECUTIVE_RECIPIENTS if audience == "executive" else []
        kind = "executive_digest" if audience == "executive" else f"department_digest:{audience}"
        res = send(kind, f"[Альянс Алтын] Дайджест внешней обстановки — {d['audience_name']} — {ru_date(d['period_end'])}",
                   html_text, recipients, d["digest_id"])
        st.info(f"{STATUS.get(res['status'], res['status']).capitalize()}. "
                + ("Письмо сохранено как файл в папке data/outbox." if res["status"] == "preview" else res["detail"]))
    if b5.button("✈ В Telegram", width="stretch"):
        from notifications import telegram_service

        res = telegram_service.send(telegram_service.digest_text(d), kind="telegram_digest")
        st.info(("Подготовлено (тестовый режим): " if res["status"] == "preview" else "") + res["detail"])
    st.markdown('<div class="note">' + ("Почта в тестовом режиме: письма не отправляются, а сохраняются как файлы. "
                                        "Чтобы отправлять, администратор настраивает почтовый сервер в файле .env."
                                        if test else "Почта настроена: письма отправляются.") + "</div>",
                unsafe_allow_html=True)

    if view == "Как документ":
        st.iframe(html_text, height=1400) if hasattr(st, "iframe") else st.html(html_text)
    else:
        st.markdown(section("Кратко"), unsafe_allow_html=True)
        st.write(d["summary"])
        st.markdown(section("Главные темы: что произошло → чем важно → кого касается → что сделать"),
                    unsafe_allow_html=True)
        for t in d["topics"]:
            with st.expander(f"{'▲' if t['impact'] > 0 else '▼' if t['impact'] < 0 else '●'} {ru_num(t['impact'])} · {t['title']}"):
                st.markdown(f"**Что произошло:** {t['summary']}  \n**Чем важно:** {t['business_impact']}  \n"
                            f"**Кого касается:** {', '.join(t['departments'])}  \n"
                            f"**Что сделать:** {t['action']}" + (f"  \n⚠ {t['caveat']}" if t["caveat"] else "")
                            + f"  \n<span class='note'>{t['source']} · {ru_date(t['date'])} · [ссылка]({t['url']})</span>",
                            unsafe_allow_html=True)

    st.markdown(section("Срочные уведомления"), unsafe_allow_html=True)
    alerts = alert_candidates(snap.active)
    st.markdown(f'<div class="note">Срочное письмо уходит, если оценка события {ru_num(config.CRITICAL_NEGATIVE_THRESHOLD, 0)} '
                f'и ниже (критично) или {ru_num(config.SIGNIFICANT_POSITIVE_THRESHOLD, 0)} и выше (большая возможность). '
                f'Остальное попадает в обычный дайджест. Пороги можно изменить в настройках.</div>', unsafe_allow_html=True)
    if alerts:
        for a in alerts:
            st.warning(f"{KIND.get(a['kind'], a['kind']).capitalize()}: {a['title']} (оценка {ru_num(a['impact'])})")
    else:
        st.caption("Сейчас нет событий, которые требуют срочного письма. Достаточно обычного дайджеста.")

    log = read_df("SELECT * FROM notification_logs ORDER BY id DESC LIMIT 50")
    if not log.empty:
        st.markdown(section("Журнал писем"), unsafe_allow_html=True)
        st.dataframe(log.assign(
            created_at=log["created_at"].map(lambda v: ru_date(v) + " " + str(v)[11:16]),
            kind=log["kind"].map(lambda k: KIND.get(k.replace("alert_", ""), "дайджест отдела" if k.startswith("department") else k)),
            status=log["status"].map(lambda s: STATUS.get(s, s)))[["created_at", "kind", "subject", "status"]]
            .rename(columns={"created_at": "Когда", "kind": "Тип", "subject": "Тема", "status": "Статус"}),
            hide_index=True, width="stretch")
