"""Страница 6 — Природа: «Будут ли перебои с дорогой и добычей?»"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import config
from analytics.nature import day_risks, expected_lost_days, passes_status
from utils.components import news_list, section_help
from utils.formatting import C, hint, kpi, status_badge
from utils.helpers import PageContext
from utils.labels import ru_num

RISK_COLOR = {"высокая": C["negative"], "средняя": "#E8A317", "низкая": C["charcoal_2"]}
WEEKDAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]


def render(ctx: PageContext) -> None:
    data, snap = ctx.data, ctx.snap
    fc = data.forecast
    ind = snap.indicators.set_index("indicator_id")
    road = float(ind.at["road_access", "value"]) if pd.notna(ind.at["road_access", "value"]) else None
    risks = day_risks(fc, road) if not fc.empty else pd.DataFrame()
    lost = expected_lost_days(risks)
    st.markdown(hint("Погода у Джеруя на 7 дней, состояние дороги и перевала, лавины и паводки, а также сколько "
                     "рабочих дней может быть потеряно. Пороги можно поменять в «Настройках»."), unsafe_allow_html=True)
    if fc.empty:
        st.info("Нет прогноза погоды.")
        return
    status = fc["data_status"].iloc[0]
    worst_av = "высокая" if (risks["avalanche"] == "высокая").any() else "средняя" if (risks["avalanche"] == "средняя").any() else "низкая"
    worst_fl = "высокая" if (risks["flood"] == "высокая").any() else "средняя" if (risks["flood"] == "средняя").any() else "низкая"
    n = config.NATURE
    c = st.columns(4)
    c[0].markdown(kpi("Ожидаемые потерянные дни", ru_num(lost, 1, False), "за ближайшие 7 дней",
                      C["negative"] if lost >= 1 else C["charcoal_2"] if lost > 0 else C["positive"],
                      help=f"Сумма вероятностей потери дня. День под угрозой при снеге ≥ {n['snow_cm']:g} см (70%), осадках ≥ "
                           f"{n['precip_mm']:g} мм (50%), морозе ниже {n['frost_c']:g} °C (50%), дороге открытой меньше "
                           f"чем на {n['road_open_pct']:g}% (80%)."), unsafe_allow_html=True)
    c[1].markdown(kpi("Лавинная опасность", worst_av.capitalize(), "максимум на неделю", RISK_COLOR[worst_av],
                      help="Снег за 3 дня ≥ 30 см — высокая, ≥ 15 см — средняя."), unsafe_allow_html=True)
    c[2].markdown(kpi("Паводковая опасность", worst_fl.capitalize(), "максимум на неделю", RISK_COLOR[worst_fl],
                      help="Тепло (выше +5 °C) и осадки ≥ 15 мм — средняя, ≥ 30 мм — высокая."), unsafe_allow_html=True)
    c[3].markdown(kpi("Дорога к руднику", f"{road:.0f}%" if road is not None else "—",
                      "дороги открыто для движения", C["negative"] if road is not None and road < 60 else None,
                      help="Доля маршрута, открытая для движения (последнее значение показателя)."), unsafe_allow_html=True)

    section_help("Прогноз погоды у Джеруя на 7 дней", "Температура (макс./мин.), осадки и снег по дням. Источник: "
                 "Open-Meteo в рабочем режиме; в демо-режиме — вымышленный прогноз.")
    st.markdown(f"<div class='note'>Источник: {fc['source'].iloc[0]} {status_badge(status)}</div>", unsafe_allow_html=True)
    r = risks
    labels = [f"{WEEKDAYS[d.weekday()]} {d:%d.%m}" for d in r["forecast_date"]]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.08,
                        subplot_titles=("Температура, °C", "Осадки, мм и снег, см"))
    fig.add_trace(go.Scatter(x=labels, y=r["t_max"], name="Днём", line=dict(color=C["orange"], width=2.5),
                             mode="lines+markers+text", text=[f"{v:.0f}°" for v in r["t_max"]], textposition="top center"),
                  row=1, col=1)
    fig.add_trace(go.Scatter(x=labels, y=r["t_min"], name="Ночью", line=dict(color=C["positive"], width=2.5),
                             mode="lines+markers+text", text=[f"{v:.0f}°" for v in r["t_min"]], textposition="bottom center"),
                  row=1, col=1)
    fig.add_trace(go.Bar(x=labels, y=r["precip_mm"], name="Осадки, мм", marker_color="#8FB3E0"), row=2, col=1)
    fig.add_trace(go.Bar(x=labels, y=r["snow_cm"], name="Снег, см", marker_color=C["charcoal_2"]), row=2, col=1)
    fig.add_hline(y=n["snow_cm"], line=dict(color=C["negative"], dash="dot", width=1), row=2, col=1,
                  annotation_text="порог снега", annotation_position="top left")
    fig.update_layout(height=460, barmode="group", bargap=0.35, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.markdown("<div class='note'>По дням: риск потери рабочего дня, лавины и паводки</div>", unsafe_allow_html=True)
    tbl = pd.DataFrame({"День": labels, "Риск потери дня": (r["loss_probability"] * 100).round(),
                        "Причина": r["loss_reasons"], "Снег за 3 дня, см": r["snow_3d"].round(),
                        "Лавины": r["avalanche"], "Паводки": r["flood"]})
    st.dataframe(tbl, hide_index=True, width="stretch", column_config={
        "Риск потери дня": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d%%")})

    section_help("Дорога и перевал", "Дорога к руднику — по показателю проезда. Перевал Отмок — по свежим новостям "
                 "(за 7 дней); если новостей нет, статус не придумывается. «Ближайшие 3 дня» — по прогнозу снега.")
    road_news = snap.active[snap.active["risk_natural"] > 0]
    st.dataframe(passes_status(road, risks, road_news, ctx.end), hide_index=True, width="stretch")

    section_help("Новости о погоде, паводках и лавинах", "Новости со сферой «Природа и погода» больше 0.")
    ev = snap.active[snap.active["risk_natural"] > 0]
    ev = ev.reindex(ev["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
    news_list(ev, data, limit=6, key="nat")
