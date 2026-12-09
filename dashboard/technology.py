"""Страница 5 — Технологии: «Что нового можем применить или чего опасаться?»"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.components import news_list, section_help
from utils.formatting import C, hint, kpi

GROUPS = {
    "Технологии добычи и переработки": r"(technolog|технолог|automation|автоматиз|artificial intelligence|ore sorting|battery-electric|drilling rig|remote-controlled|модернизац|инновац)",
    "Оборудование и запчасти": r"(equipment|оборудован|spare part|запчаст|excavator|haul truck|explosive|sanction)",
    "Киберугрозы": r"(cyber|кибер|ransomware|phishing|malware|scada|hack)",
    "Энергия и инфраструктура": r"(electricity|электроэнерг|электросет|outage|grid|road|дорог|перевал|pass )",
}


def render(ctx) -> None:
    snap, data = ctx.snap, ctx.data
    ev = snap.active[snap.active["risk_technological"] > 0].copy()
    ev["blob"] = (ev["title"] + " " + ev["text"]).str.lower()
    st.markdown(hint("Новости о технологиях, оборудовании, энергии и киберугрозах. Каждая помечена: "
                     "<b>🔵 возможность</b> — можно применить или это облегчит работу, <b>🔴 угроза</b> — стоит "
                     "подготовиться."), unsafe_allow_html=True)
    opp = ev[ev["direction"] > 0].drop_duplicates("cluster_id")
    thr = ev[ev["direction"] < 0].drop_duplicates("cluster_id")
    cyber = ev[ev["blob"].str.contains(GROUPS["Киберугрозы"], regex=True)]
    c = st.columns(3)
    c[0].markdown(kpi("Возможностей", str(len(opp)), "новые технологии и улучшения", C["positive"] if len(opp) else None,
                      help="Новости со сферой «Техника и инфраструктура», которые хороши для компании."),
                  unsafe_allow_html=True)
    c[1].markdown(kpi("Угроз", str(len(thr)), "сбои, дефицит, задержки поставок", C["negative"] if len(thr) else None,
                      help="Новости со сферой «Техника и инфраструктура», которые плохи для компании."),
                  unsafe_allow_html=True)
    c[2].markdown(kpi("Киберугрозы", str(len(cyber)), "атаки и предупреждения для промышленности",
                      C["negative"] if len(cyber) else None,
                      help="Новости с упоминанием вирусов-вымогателей, фишинга, атак на системы управления."),
                  unsafe_allow_html=True)

    tabs = st.tabs([f"{g} ({int(ev['blob'].str.contains(p, regex=True).sum())})" for g, p in GROUPS.items()]
                   + [f"Все ({len(ev)})"])
    for tab, (g, p) in zip(tabs, list(GROUPS.items()) + [("Все", ".")]):
        with tab:
            sub = ev[ev["blob"].str.contains(p, regex=True)]
            sub = sub.reindex(sub["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
            left, right = st.columns(2)
            with left:
                section_help("🔵 Возможности — что можно применить", "Новости с положительной оценкой для компании.")
                news_list(sub[sub["direction"] > 0], data, limit=6, threat_words=True, key=f"opp_{g}", empty="Возможностей не найдено.")
            with right:
                section_help("🔴 Угрозы — чего опасаться", "Новости с отрицательной оценкой для компании.")
                news_list(sub[sub["direction"] < 0], data, limit=6, threat_words=True, key=f"thr_{g}", empty="Угроз не найдено.")
