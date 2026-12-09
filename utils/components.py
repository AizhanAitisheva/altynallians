"""Общие элементы страниц: «как посчитано», оценка полезности, список новостей."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

import config
from analytics.feedback import SCALE, predicted_usefulness, record
from analytics.reliability import STATUS_LABELS
from digest.recommendations import assess
from utils.formatting import direction_badge, section
from utils.labels import ru_date, ru_num


def section_help(title: str, how: str) -> None:
    """Заголовок блока + значок «как посчитано»."""
    c1, c2 = st.columns([5, 1])
    c1.markdown(section(title), unsafe_allow_html=True)
    with c2.popover("ⓘ", help="Как посчитано"):
        st.markdown(f"**Как посчитано**\n\n{how}")


def rate_widget(news_id: str, key: str, default_dept: str | None = None) -> None:
    """Кнопка «Оценить пользу» с выбором 0–5 и отдела."""
    with st.popover("👍 Оценить пользу"):
        st.markdown("**Насколько эта новость полезна для работы?**")
        score = st.radio("Оценка", list(range(6)), horizontal=True, key=f"r_{key}",
                         format_func=lambda k: str(k), label_visibility="collapsed")
        st.caption(f"{score} — {SCALE[score]}")
        opts = config.PILOT_DEPARTMENTS + [d for d in config.DEPARTMENT_ORDER if d not in config.PILOT_DEPARTMENTS]
        idx = opts.index(default_dept) if default_dept in opts else 0
        dept = st.selectbox("Ваш отдел", opts, index=idx, key=f"d_{key}",
                            format_func=lambda d: config.DEPARTMENTS[d]["name"])
        if st.button("Отправить оценку", key=f"b_{key}"):
            record(news_id, dept, int(score), user="сотрудник (дашборд)", model_score=_model_score(news_id, dept))
            st.success("Спасибо! Оценка сохранена и будет учтена при дообучении.")


def _model_score(news_id: str, dept: str) -> int | None:
    data = st.session_state.get("_run_data")
    if data is None:
        return None
    ev = data.events[data.events["news_id"] == news_id]
    if ev.empty:
        return None
    e = ev.iloc[0]
    m = data.dept_impacts[(data.dept_impacts["event_id"] == e["event_id"]) & (data.dept_impacts["department_id"] == dept)]
    return predicted_usefulness(int(e["relevant"]), float(m["coefficient"].iloc[0]) if len(m) else 0.0, float(e["magnitude"]))


def news_list(events: pd.DataFrame, data, limit: int = 6, threat_words: bool = False, key: str = "nl",
              empty: str = "За выбранный период таких новостей нет.") -> None:
    """Компактный список новостей: заголовок, оценка, достоверность, что сделать, ссылка, оценка пользы."""
    if events.empty:
        st.info(empty)
        return
    for i, (_, e) in enumerate(events.head(limit).iterrows()):
        cls = "neg" if e["direction"] < 0 else "pos" if e["direction"] > 0 else ""
        if abs(e["impact"]) >= config.ATTENTION_THRESHOLD:
            cls += " hi"
        a = assess(e)
        deps = data.dept_impacts[data.dept_impacts["event_id"] == e["event_id"]].sort_values("coefficient", ascending=False)
        dnames = ", ".join(config.DEPARTMENTS[d]["name"] for d in deps["department_id"].head(4))
        st.markdown(f"""
<div class="ncard {cls}">
  <div class="h">{html.escape(e['title'])}</div>
  <div class="m">{html.escape(e['source_name'])} · {ru_date(e['published_at'])} ·
   <a href="{html.escape(e['url'])}" target="_blank">исходная новость ↗</a></div>
  <div>{direction_badge(e['direction'], threat_words)} &nbsp;оценка <b>{ru_num(e['impact'])}</b> из ±5 ·
   {html.escape(STATUS_LABELS.get(e['reliability_status'], '').split(' — ')[0])}</div>
  <div class="x"><b>Кого касается:</b> {html.escape(dnames or '—')}</div>
  <div class="x"><b>Что сделать:</b> {html.escape(a['action'])}{(' <i>(' + html.escape(a['caveat']) + ')</i>') if a['caveat'] else ''}</div>
</div>""", unsafe_allow_html=True)
        rate_widget(e["news_id"], f"{key}_{i}_{e['news_id']}")
