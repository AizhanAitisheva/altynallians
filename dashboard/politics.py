"""Страница 3 — Политика и право: «Какие решения власти нас заденут и когда?»"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.legislation import PIPELINE_LABEL, build_tracker
from utils.components import news_list, section_help
from utils.formatting import hint, kpi
from utils.helpers import PageContext


def render(ctx: PageContext) -> None:
    snap, data = ctx.snap, ctx.data
    rel = data.events[(data.events["relevant"] == 1) & (data.events["published_at"] <= pd.Timestamp(ctx.end))]
    tracker = build_tracker(rel)
    st.markdown(hint(f"Законы, постановления и проекты, которые могут затронуть компанию. Путь закона: "
                     f"<b>{PIPELINE_LABEL}</b>. Чем дальше стадия, тем выше вероятность, что решение вступит в силу."),
                unsafe_allow_html=True)
    neg = tracker[tracker["direction"] < 0] if not tracker.empty else tracker
    soon = neg[neg["deadline"] != "не указан"] if not neg.empty else neg
    c = st.columns(3)
    c[0].markdown(kpi("Инициатив отслеживается", str(len(tracker)), "законы, постановления, проекты",
                      help="Новости о законах группируются по теме; одна инициатива — одна строка."),
                  unsafe_allow_html=True)
    c[1].markdown(kpi("Неблагоприятных для компании", str(len(neg)), "оценка эффекта ниже 0",
                      help="Эффект — самая сильная оценка новостей по этой инициативе (−5…+5)."),
                  unsafe_allow_html=True)
    c[2].markdown(kpi("С известной датой вступления", str(len(soon)),
                      ", ".join(sorted(set(soon["deadline"]))) if len(soon) else "—",
                      help="Дата ищется в тексте новостей («с 1 января» и т. п.)."), unsafe_allow_html=True)

    section_help("Законы и проекты", "Стадия — самая продвинутая из известных по новостям. Вероятность принятия — "
                 "экспертная оценка по стадии: обсуждение 40%, внесён 55%, 1-е чтение 70%, 2-е чтение 80%, принят "
                 "парламентом 95%, подписан или действует 100%. Её нужно уточнить на истории законов КР. "
                 "Эффект — оценка новостей по инициативе от −5 до +5.")
    if tracker.empty:
        st.info("За выбранный период нет новостей о законах и решениях власти.")
    else:
        tbl = pd.DataFrame({
            "Инициатива": tracker["name"], "Стадия": tracker["stage_label"],
            "Вероятность принятия": tracker["probability"] * 100,
            "Эффект для компании": tracker["effect"],
            "Влияние": tracker["direction"].map({1: "🔵 возможность", -1: "🔴 угроза", 0: "⚪ нейтрально"}),
            "Вступает в силу": tracker["deadline"], "История": tracker["history"],
            "Последняя новость": tracker["last_news"], "Ссылка": tracker["url"]})
        st.dataframe(tbl, hide_index=True, width="stretch", column_config={
            "Вероятность принятия": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%"),
            "Эффект для компании": st.column_config.NumberColumn(format="%+.2f"),
            "Ссылка": st.column_config.LinkColumn("Ссылка", display_text="открыть")})
        st.markdown("<div class='note'>⚠ Опровергнутые слухи остаются в таблице с вероятностью 0%, чтобы было видно, "
                    "что вопрос закрыт.</div>", unsafe_allow_html=True)

    section_help("Лента новостей о власти и законах", "Новости со сферой «Политика и законы» больше 0 за выбранный "
                 "период, сначала самые влиятельные.")
    ev = snap.active[snap.active["risk_political"] > 0]
    ev = ev.reindex(ev["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
    news_list(ev, data, limit=8, key="pol")
