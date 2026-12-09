"""Альянс Алтын — внешняя обстановка. Запуск:  streamlit run app.py"""
from __future__ import annotations

from datetime import timedelta

import pandas as pd
import streamlit as st

import config
from collectors.source_registry import SOURCE_BY_ID
from dashboard import (departments, economy, feedback_page, home, methodology, nature_page, news_feed, politics,
                       risk_analysis, settings_page, smart_digest, society, technology)
from utils.formatting import CSS, page_header, register_template
from utils.helpers import PageContext, cached_run, cached_snapshot, ensure_data, latest_run_id, refresh
from utils.labels import now_str

st.set_page_config(page_title="Альянс Алтын · Внешняя обстановка", page_icon=str(config.ASSETS_DIR / "logo.png"),
                   layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
register_template()

MAIN = {  # название: (модуль, вопрос из ТЗ)
    "Главная": (home, "Как у нас дела сегодня и почему изменилось?"),
    "Экономика": (economy, "Как рынок влияет на выручку и затраты?"),
    "Политика и право": (politics, "Какие решения власти нас заденут и когда?"),
    "Социум": (society, "Растёт ли напряжённость вокруг рудника?"),
    "Технологии": (technology, "Что нового можем применить или чего опасаться?"),
    "Природа": (nature_page, "Будут ли перебои с дорогой и добычей?"),
    "Обратная связь": (feedback_page, "Учится ли система и кому она полезна?"),
}
TOOLS = {
    "Все новости": (news_feed, "Поиск и подробный разбор каждой новости"),
    "Отделы": (departments, "Как обстановка влияет на каждый отдел?"),
    "Риски по направлениям": (risk_analysis, "Где сейчас главные риски?"),
    "Дайджест": (smart_digest, "Готовый отчёт для руководства и отделов"),
    "Как это работает": (methodology, "Методика, источники и качество"),
    "Настройки": (settings_page, "Веса и пороги — можно менять без программиста"),
}
ALL = {**MAIN, **TOOLS}
SLUGS = {"home": "Главная", "economy": "Экономика", "politics": "Политика и право", "society": "Социум",
         "tech": "Технологии", "nature": "Природа", "feedback": "Обратная связь", "news": "Все новости",
         "digest": "Дайджест", "settings": "Настройки"}

ensure_data()
run_id = latest_run_id()
data = cached_run(run_id)
st.session_state["_run_data"] = data

# ---------- оценка по ссылке из дайджеста: ?rate=<news_id>&dept=<отдел>&score=<0..5>
qp = st.query_params
if "rate" in qp and "score" in qp:
    from analytics.feedback import record

    try:
        dept = qp.get("dept") if qp.get("dept") in config.DEPARTMENTS else None
        record(qp["rate"], dept or "executive", int(qp["score"]), user="сотрудник (дайджест)")
        st.toast(f"Спасибо! Оценка {qp['score']} сохранена.", icon="✅")
    except Exception as exc:  # pragma: no cover
        st.toast(f"Не удалось сохранить оценку: {exc}")
    st.query_params.clear()
    st.session_state["page"] = "Обратная связь"
if "page" in qp and qp["page"] in SLUGS:
    st.session_state["page"] = SLUGS[qp["page"]]

st.session_state.setdefault("page", "Главная")


def _go(key: str, other: str) -> None:
    val = st.session_state.get(key)
    if val:
        st.session_state["page"] = val
        st.session_state[other] = None


max_d = pd.Timestamp(data.run["reference_date"]).date()
min_d = min(data.events["published_at"].min().date(), max_d - timedelta(days=config.HISTORY_DAYS - 1))
is_demo = data.run["data_mode"] != "live" or (data.events["data_status"] == "demo").all()

with st.sidebar:
    st.image(str(config.ASSETS_DIR / "logo.png"), width=170)
    st.markdown("<div class='note' style='margin-top:-6px'>Внешняя обстановка · аналитика для решений</div>",
                unsafe_allow_html=True)
    page = st.session_state["page"]
    st.markdown("<div class='nav-h'>Дашборд</div>", unsafe_allow_html=True)
    st.radio("Дашборд", list(MAIN), index=list(MAIN).index(page) if page in MAIN else None, key="nav_main",
             label_visibility="collapsed", on_change=_go, args=("nav_main", "nav_tools"))
    st.markdown("<div class='nav-h'>Инструменты</div>", unsafe_allow_html=True)
    st.radio("Инструменты", list(TOOLS), index=list(TOOLS).index(page) if page in TOOLS else None, key="nav_tools",
             label_visibility="collapsed", on_change=_go, args=("nav_tools", "nav_main"))

    st.markdown("<div class='nav-h'>Фильтры</div>", unsafe_allow_html=True)
    period = st.radio("Период", ["7 дней", "30 дней", "90 дней", "Свой"], index=1, horizontal=True, key="period")
    if period == "Свой":
        rng = st.date_input("Даты", (max_d - timedelta(days=29), max_d), min_value=min_d, max_value=max_d,
                            format="DD.MM.YYYY", key="custom_range")
        start, end = rng if isinstance(rng, tuple) and len(rng) == 2 else (max_d - timedelta(days=29), max_d)
    else:
        days = int(period.split()[0])
        start, end = max_d - timedelta(days=days - 1), max_d
    dep_opts = ["all"] + config.PILOT_DEPARTMENTS + [d for d in config.DEPARTMENT_ORDER if d not in config.PILOT_DEPARTMENTS]
    dept = st.selectbox("Отдел", dep_opts, key="dept_filter",
                        format_func=lambda d: "Все отделы" if d == "all" else
                        ("★ " if d in config.PILOT_DEPARTMENTS else "") + config.DEPARTMENTS[d]["name"])
    with st.expander("Ещё фильтры"):
        src_ids = sorted(data.events["source_id"].unique())
        sources = st.multiselect("Источник новостей", src_ids, placeholder="все источники", key="src_filter",
                                 format_func=lambda s: SOURCE_BY_ID[s].name if s in SOURCE_BY_ID else s)
        categories = st.multiselect("Направление", config.CATEGORIES, placeholder="все направления", key="cat_filter",
                                    format_func=lambda c: config.CATEGORY_LABELS[c])
    st.markdown("<div class='nav-h'>Данные</div>", unsafe_allow_html=True)
    if st.button("Обновить данные"):
        with st.spinner("Собираем данные и пересчитываем…"):
            res = refresh()
        st.success("Готово")
        st.rerun()
    st.caption(f"Последнее обновление: {now_str(data.run['started_at'])}  \n"
               f"Данные на: {max_d:%d.%m.%Y}  \n★ — пилотные отделы")

departments_sel = [] if dept == "all" else [dept]
snap = cached_snapshot(run_id, start, end, tuple(sources), tuple(categories), tuple(departments_sel))
ctx = PageContext(data, snap, start, end, sources, categories, departments_sel, is_demo,
                  period_label=f"{start:%d.%m.%Y} – {end:%d.%m.%Y}", updated=now_str(data.run["started_at"]))

page = st.session_state["page"]
module, question = ALL[page]
num = (list(MAIN).index(page) + 1) if page in MAIN else (len(MAIN) + list(TOOLS).index(page) + 1)
sub = f"{question} · период {ctx.period_label}" + (f" · отдел: {config.DEPARTMENTS[dept]['name']}" if dept != "all" else "")
st.markdown(page_header(num, page, sub, ctx.updated, is_demo), unsafe_allow_html=True)
module.render(ctx)
