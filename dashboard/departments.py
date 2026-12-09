"""Страница 3 — Отделы (все 18 подразделений)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from analytics.external_scoring import direction_value, impact_from_z
from analytics.impact_index import interpret
from digest.recommendations import assess
from utils.formatting import C, diverging_color, fmt, hint, kpi, section, value_color
from utils.helpers import PageContext
from utils.labels import DATA_STATUS, change_words, ru_num


def _trend(cur, prev) -> str:
    if cur is None or prev is None or pd.isna(cur) or pd.isna(prev):
        return "—"
    d = cur - prev
    return "▲ лучше" if d > 0.02 else "▼ хуже" if d < -0.02 else "► без изменений"


def render(ctx: PageContext) -> None:
    snap, data = ctx.snap, ctx.data
    dep = snap.departments.merge(snap.departments_prev[["department_id", "index_value"]].rename(
        columns={"index_value": "previous"}), on="department_id")
    order = dep.sort_values("index_value", na_position="first")

    st.markdown(hint("Своя оценка обстановки для каждого отдела: учитываются только новости и показатели, "
                     "которые касаются именно его. <b>Ниже 0 — обстановка мешает работе отдела, выше 0 — помогает.</b>"),
                unsafe_allow_html=True)
    st.markdown(section("Сравнение отделов"), unsafe_allow_html=True)
    vals = order["index_value"]
    fig = go.Figure(go.Bar(
        y=order["department"], x=vals.fillna(0), orientation="h",
        marker=dict(color=[diverging_color(v) if pd.notna(v) else C["neutral"] for v in vals]),
        text=[fmt(v) if pd.notna(v) else "мало данных" for v in vals], textposition="outside",
        customdata=order["n_events"],
        hovertemplate="%{y}<br>оценка %{x:+.2f}<br>новостей: %{customdata}<extra></extra>"))
    lim = max(1.0, float(vals.abs().max()) + 0.6) if vals.notna().any() else 1.0
    fig.update_layout(height=580, xaxis=dict(range=[-min(5, lim), min(5, lim)], title="оценка отдела (−5 … +5)"),
                      margin=dict(l=290, r=40, t=10, b=40), bargap=0.3)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    tbl = pd.DataFrame({"Отдел": dep["department"], "Сейчас": dep["index_value"], "Вчера": dep["previous"],
                        "Динамика": [_trend(a, b) for a, b in zip(dep["index_value"], dep["previous"])],
                        "Новостей": dep["n_events"], "Показателей": dep["n_indicators"],
                        "Статус": dep["status"].map({"ok": "оценка есть", "insufficient data": "мало данных"})})
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config={"Сейчас": st.column_config.NumberColumn(format="%+.2f"),
                                "Вчера": st.column_config.NumberColumn(format="%+.2f")})

    st.markdown(section("Подробно по отделу"), unsafe_allow_html=True)
    default = ctx.departments[0] if ctx.departments else "procurement"
    dep_id = st.selectbox("Выберите отдел", config.DEPARTMENT_ORDER, index=config.DEPARTMENT_ORDER.index(default),
                          format_func=lambda d: config.DEPARTMENTS[d]["name"])
    row = dep.set_index("department_id").loc[dep_id]
    cur = None if pd.isna(row["index_value"]) else float(row["index_value"])
    prev = None if pd.isna(row["previous"]) else float(row["previous"])
    st.markdown(f'<div class="note">{config.DEPARTMENTS[dep_id]["description"]}</div>', unsafe_allow_html=True)
    c = st.columns(4)
    c[0].markdown(kpi("Оценка сейчас", fmt(cur), interpret(cur)[0], value_color(cur)), unsafe_allow_html=True)
    c[1].markdown(kpi("Вчера", fmt(prev), change_words(None if cur is None or prev is None else cur - prev)),
                  unsafe_allow_html=True)
    c[2].markdown(kpi("Новостей", str(int(row["n_events"])), "касаются этого отдела"), unsafe_allow_html=True)
    c[3].markdown(kpi("Показателей", str(int(row["n_indicators"])), "цены, погода, дороги и т.п."),
                  unsafe_allow_html=True)
    if cur is None:
        st.markdown('<div class="warnbox">По этому отделу за выбранный период мало данных, поэтому оценка не '
                    'показывается (это не то же самое, что 0).</div>', unsafe_allow_html=True)

    imp = data.dept_impacts[data.dept_impacts["department_id"] == dep_id]
    ev = snap.active.merge(imp[["event_id", "coefficient", "explanation"]].rename(
        columns={"explanation": "dept_explanation"}), on="event_id")
    ev["dept_contribution"] = ev["impact"] * ev["effective_weight"] * ev["coefficient"]

    left, right = st.columns([1.3, 1])
    with left:
        h = data.department_history[data.department_history["department_id"] == dep_id]
        fig = go.Figure()
        fig.add_hline(y=0, line=dict(color="#9E9E99", width=1))
        fig.add_trace(go.Scatter(x=h["index_date"], y=h["index_value"], line=dict(color=C["orange"], width=2.5),
                                 name="Оценка отдела", hovertemplate="%{x|%d.%m}: %{y:+.2f}<extra></extra>"))
        fig.update_layout(height=280, title="Как менялась оценка (все источники)", yaxis=dict(title="оценка"),
                          xaxis=dict(tickformat="%d.%m"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        if not ev.empty:
            w = ev["effective_weight"] * ev["coefficient"]
            prof = {config.CATEGORY_LABELS[c]: float((ev[f"risk_{c}"] * w).sum() / w.sum()) for c in config.CATEGORIES}
            fig = go.Figure(go.Bar(x=list(prof.values()), y=list(prof.keys()), orientation="h",
                                   marker_color=list(config.CATEGORY_COLORS.values()),
                                   hovertemplate="%{y}: %{x:.1f} из 5<extra></extra>"))
            fig.update_layout(height=280, title="Главные сферы риска для отдела", xaxis=dict(range=[0, 5]),
                              yaxis=dict(autorange="reversed"), margin=dict(l=170))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown(section("Важные новости для этого отдела"), unsafe_allow_html=True)
    if ev.empty:
        st.info("За выбранный период нет новостей, которые касаются этого отдела.")
    else:
        top = ev.reindex(ev["dept_contribution"].abs().sort_values(ascending=False).index).head(8)
        st.dataframe(pd.DataFrame({
            "Событие": top["title"], "Дата": top["published_at"].dt.strftime("%d.%m"),
            "Оценка (−5…+5)": top["impact"], "Насколько касается отдела": top["coefficient"],
            "Почему касается": top["dept_explanation"]}),
            hide_index=True, width="stretch",
            column_config={"Оценка (−5…+5)": st.column_config.NumberColumn(format="%+.2f"),
                           "Насколько касается отдела": st.column_config.ProgressColumn(
                               min_value=0, max_value=1, format="%.0f%%" if False else "%.2f")})

    st.markdown(section("Внешние показатели для этого отдела"), unsafe_allow_html=True)
    rows = []
    for _, r in snap.indicators.iterrows():
        spec = config.INDICATORS[r["indicator_id"]]
        m = spec["departments"].get(dep_id, 0)
        if m <= 0:
            continue
        e = impact_from_z(r["z_score"], direction_value(spec, dep_id)) if pd.notna(r["z_score"]) else np.nan
        rows.append({"Показатель": r["name"], "Значение": r["value"], "Ед. изм.": r["unit"],
                     "Для отдела": "помогает" if e > 0.25 else "мешает" if e < -0.25 else "нейтрально" if pd.notna(e) else "нет данных",
                     "Оценка (−5…+5)": e, "Данные": DATA_STATUS.get(r["data_status"], r["data_status"]),
                     "Примечание": "своя валютная позиция отдела" if dep_id in spec.get("department_exposure", {}) else ""})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={"Оценка (−5…+5)": st.column_config.NumberColumn(format="%+.2f"),
                                    "Значение": st.column_config.NumberColumn(format="%.2f")})
    else:
        st.caption("К этому отделу не привязаны внешние показатели.")

    st.markdown(section("На что обратить внимание"), unsafe_allow_html=True)
    if ev.empty:
        st.caption("Сейчас внешняя обстановка не требует особого внимания этого отдела.")
    else:
        shown = set()
        for _, e in ev.reindex(ev["dept_contribution"].abs().sort_values(ascending=False).index).iterrows():
            a = assess(e)
            if a["action"] in shown or len(shown) >= 5:
                continue
            shown.add(a["action"])
            st.markdown(f"- **{a['action']}**  \n  <span class='note'>Причина: {e['title']} "
                        f"(оценка {ru_num(e['impact'])})"
                        f"{' — ' + a['caveat'] if a['caveat'] else ''}</span>", unsafe_allow_html=True)
