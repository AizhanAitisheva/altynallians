"""Страница 1 — Главная: «Как у нас дела сегодня и почему изменилось?»"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from analytics.impact_index import interpret
from analytics.snapshot import movement_by_category
from utils.components import news_list, section_help
from utils.formatting import C, diverging_color, fmt, hero_bg, kpi, zone_color
from utils.helpers import PageContext
from utils.labels import change_words, reliability_word, ru_date, ru_num

KEY_METRICS = ["gold_price", "usd_kgs", "diesel_price", "electricity_tariff", "temperature"]


def index_scale(value: float | None) -> go.Figure:
    fig = go.Figure()
    bands = [(-5, -0.5, "#FBD9D0"), (-0.5, 0.5, "#EDEDEB"), (0.5, 5, "#D8E4F5")]
    for a, b, col in bands:
        fig.add_shape(type="rect", x0=a, x1=b, y0=0, y1=1, fillcolor=col, line=dict(width=0))
    for x, t in [(-3, "угроза"), (0, "нейтрально"), (3, "возможность")]:
        fig.add_annotation(x=x, y=0.5, text=t, showarrow=False, font=dict(size=12, color="#444"))
    if value is not None:
        fig.add_shape(type="line", x0=value, x1=value, y0=-0.25, y1=1.25, line=dict(color=C["black"], width=3))
        fig.add_annotation(x=value, y=1.32, text=f"<b>сейчас {ru_num(value)}</b>", showarrow=False, yanchor="bottom",
                           font=dict(size=13, color=C["black"]))
    fig.update_layout(height=92, margin=dict(l=8, r=8, t=28, b=22), showlegend=False,
                      xaxis=dict(range=[-5, 5], tickvals=list(range(-5, 6)), showgrid=False, ticks=""),
                      yaxis=dict(visible=False, range=[-0.3, 1.9]))
    return fig


def history_chart(ctx: PageContext) -> go.Figure:
    snap, data = ctx.snap, ctx.data
    h = snap.history
    fig = go.Figure()
    fig.add_hrect(y0=-0.5, y1=0.5, fillcolor="rgba(167,167,167,0.12)", line_width=0)
    fig.add_hline(y=0, line=dict(color="#9E9E99", width=1))
    fig.add_trace(go.Scatter(x=h["index_date"], y=h["combined_index"], name="Индекс",
                             line=dict(color=C["orange"], width=2.8),
                             hovertemplate="%{x|%d.%m}: %{y:+.2f}<extra>Индекс</extra>"))
    ew = data.forecasts[data.forecasts["method"] == "EWMA"].copy()
    if not ew.empty and not snap.filters_active:
        ew["target_date"] = pd.to_datetime(ew["target_date"])
        last = h.dropna(subset=["combined_index"]).tail(1)
        xs = list(last["index_date"]) + list(ew["target_date"])
        ys = list(last["combined_index"]) + list(ew["value"])
        if ew["lower"].notna().any():
            fig.add_trace(go.Scatter(x=list(ew["target_date"]) + list(ew["target_date"][::-1]),
                                     y=list(ew["upper"]) + list(ew["lower"][::-1]), fill="toself", mode="lines",
                                     fillcolor="rgba(252,176,24,0.22)", line=dict(width=0), hoverinfo="skip",
                                     name="Коридор прогноза"))
        fig.add_trace(go.Scatter(x=xs, y=ys, name="Прогноз на 7 дней", mode="lines+markers",
                                 line=dict(color=C["orange"], width=1.8, dash="dash"),
                                 marker=dict(size=7, symbol="circle-open"),
                                 hovertemplate="%{x|%d.%m}: %{y:+.2f}<extra>Прогноз</extra>"))
    vals = pd.concat([h["combined_index"], ew["upper"] if not ew.empty else pd.Series(dtype=float),
                      ew["lower"] if not ew.empty else pd.Series(dtype=float)]).dropna()
    lo, hi = (vals.min(), vals.max()) if len(vals) else (-1, 1)
    pad = max(0.4, (hi - lo) * 0.15)
    fig.update_layout(height=340, hovermode="x unified", xaxis=dict(tickformat="%d.%m"),
                      yaxis=dict(title="ниже 0 — угроза · выше 0 — возможность",
                                 range=[max(-5, lo - pad), min(5, hi + pad)]))
    return fig


def render(ctx: PageContext) -> None:
    snap, data = ctx.snap, ctx.data
    value = snap.combined.value
    status, _ = interpret(value)
    change = None if value is None or snap.previous_value is None else value - snap.previous_value
    hi_ev = snap.active[snap.active["impact"].abs() >= config.ATTENTION_THRESHOLD]
    crit = snap.active[(snap.active["impact"] <= config.CRITICAL_NEGATIVE_THRESHOLD) |
                       (snap.active["impact"] >= config.SIGNIFICANT_POSITIVE_THRESHOLD)]
    rel = snap.reliability
    cats = snap.category_index.set_index("category")
    cats_prev = snap.category_index_prev.set_index("category")

    # ---------- коротко ----------
    act = snap.active.drop_duplicates("cluster_id")
    worst = act[act["direction"] < 0].sort_values("contribution").head(3)
    best = act[act["direction"] > 0].sort_values("contribution", ascending=False).head(2)
    mv = movement_by_category(snap)
    if value is None:
        lead = "<div class='big'>Недостаточно данных</div>За выбранный период и отдел нет данных для оценки."
    else:
        weakest = cats["index_value"].dropna().sort_values().head(1)
        weak_txt = (f" Самое слабое направление — <b>{weakest.index.map(config.CATEGORY_LABELS.get)[0].lower()}</b> "
                    f"({ru_num(weakest.iloc[0])}).") if len(weakest) else ""
        lead = (f"<div class='big'>Обстановка для компании: <span style='color:{zone_color(value)}'>{status.lower()}</span>"
                f" ({ru_num(value)})</div>За сутки: {change_words(change)}.{weak_txt}"
                + ("<div style='margin-top:6px'><b>Главные угрозы:</b><ul>" + "".join(
                    f"<li>{html.escape(t)}</li>" for t in worst["title"]) + "</ul></div>" if len(worst) else "")
                + ("<div><b>Возможности:</b><ul>" + "".join(f"<li>{html.escape(t)}</li>" for t in best["title"])
                   + "</ul></div>" if len(best) else ""))
    st.markdown(f"<div class='lead'>{lead}</div>", unsafe_allow_html=True)

    # ---------- плитки ----------
    cols = st.columns([1.5, 1, 1, 1, 1])
    cols[0].markdown(kpi("Общий индекс", fmt(value), f"<b>{status}</b> · шкала от −5 до +5", hero=True,
                         bg=hero_bg(value),
                         help="Средневзвешенная оценка всех новостей и внешних показателей за период. Свежие и "
                              "надёжные весят больше, повторы не учитываются дважды."), unsafe_allow_html=True)
    cols[1].markdown(kpi("Изменение за день", fmt(change) if change is not None else "—", change_words(change),
                         diverging_color(change) if change is not None else None,
                         help="Индекс сегодня минус индекс вчера. Почему — смотрите блок «Что изменилось за день»."),
                     unsafe_allow_html=True)
    cols[2].markdown(kpi("Критических событий", f"{len(crit)}", f"важных (|оценка| ≥ {ru_num(config.ATTENTION_THRESHOLD, 1, False)}): {len(hi_ev)}",
                         C["negative"] if len(crit) else None,
                         help=f"Критическое — оценка {ru_num(config.CRITICAL_NEGATIVE_THRESHOLD, 0)} и ниже или "
                              f"{ru_num(config.SIGNIFICANT_POSITIVE_THRESHOLD, 0)} и выше: о нём сразу уходит уведомление."),
                     unsafe_allow_html=True)
    rw = rel.get("weighted_reliability") if rel else None
    cols[3].markdown(kpi("Достоверность", reliability_word(rw).capitalize(),
                         f"{rel.get('share_verified_or_corroborated', 0) * 100:.0f}% данных подтверждены" if rel else "нет данных",
                         help="0,5 × надёжность источника + 0,3 × подтверждения из других источников + 0,2 × полнота. "
                              "Высокая — от 0,75, средняя — от 0,55."), unsafe_allow_html=True)
    ew = data.forecasts[data.forecasts["method"] == "EWMA"].sort_values("target_date")
    if not ew.empty and not snap.filters_active:
        cols[4].markdown(kpi("Прогноз на 7 дней", fmt(ew["value"].iloc[-1]), "примерный (демо-данные)" if ctx.is_demo
                             else "примерный", zone_color(ew["value"].iloc[-1]),
                             help=f"Экспоненциальное сглаживание (λ = {config.EWMA_LAMBDA}). Коридор — ±1,96 средней "
                                  f"ошибки прогноза. Пока прогноз не точнее правила «завтра = сегодня»."), unsafe_allow_html=True)
    else:
        cols[4].markdown(kpi("Прогноз на 7 дней", "—", "только для общего индекса без фильтров",
                             help="Прогноз строится по общему индексу компании."), unsafe_allow_html=True)
    st.plotly_chart(index_scale(value), width="stretch", config={"displayModeBar": False})

    # ---------- 5 направлений ----------
    section_help("Пять направлений", "Индекс направления = средневзвешенная оценка новостей этой сферы и связанных "
                 "внешних показателей (например, цена золота и курс — в «Экономике», погода — в «Природе»). "
                 "Шкала та же: от −5 до +5.")
    cc = st.columns(5)
    for col, c in zip(cc, config.CATEGORIES):
        v = cats.at[c, "index_value"]
        pv = cats_prev.at[c, "index_value"] if c in cats_prev.index else None
        d = None if v is None or pv is None or pd.isna(v) or pd.isna(pv) else v - pv
        col.markdown(kpi(config.CATEGORY_LABELS[c], fmt(v) if v is not None and not pd.isna(v) else "—",
                         f"за день: {change_words(d)}<br>новостей {int(cats.at[c, 'n_events'])}, показателей {int(cats.at[c, 'n_indicators'])}",
                         zone_color(v), mini=True), unsafe_allow_html=True)

    # ---------- ключевые показатели ----------
    section_help("Основные показатели", "Текущее значение и изменение за месяц. «Выше/ниже обычного» — сравнение "
                 "с нормой за последние месяцы (для погоды — с этим же временем года). Отклонение больше 2 "
                 "обычных колебаний считается сильным.")
    ind = snap.indicators.set_index("indicator_id")
    kc = st.columns(len(KEY_METRICS))
    for col, k in zip(kc, KEY_METRICS):
        r = ind.loc[k]
        z = r["z_score"]
        norm = ("в пределах нормы" if pd.isna(z) or abs(z) < 1 else ("выше обычного" if z > 0 else "ниже обычного")
                + (" (сильно)" if not pd.isna(z) and abs(z) >= 2 else ""))
        ch = r["pct_change_30d"]
        col.markdown(kpi(config.INDICATORS[k]["label"], f"{ru_num(r['value'], 1 if abs(r['value']) < 1000 else 0, False)}",
                         f"{config.INDICATORS[k]['unit']} · за месяц {ru_num(ch, 1) + '%' if pd.notna(ch) else '—'}<br>"
                         f"<span style='color:{zone_color(r['impact_score'])}'>{norm}</span>", mini=True),
                     unsafe_allow_html=True)

    # ---------- график и разложение ----------
    left, right = st.columns([1.7, 1])
    with left:
        section_help("Индекс за период и прогноз", "Оранжевая линия — индекс по дням. Пунктир — прогноз на 7 дней, "
                     "жёлтая область — коридор, в котором индекс вероятно окажется. Серая полоса — нейтральная зона.")
        st.plotly_chart(history_chart(ctx), width="stretch")
    with right:
        section_help("Что изменилось за день", "Изменение индекса за сутки разложено по направлениям: вклад каждой "
                     "новости делится между её сферами, вклад показателя относится к его направлению. Сумма "
                     "столбиков равна изменению индекса.")
        if mv.empty or change is None:
            st.info("Нет данных для сравнения с вчерашним днём.")
        else:
            st.markdown(f"<div class='note'>Итого за день: <b>{ru_num(change)}</b>. Красное — отняло, синее — добавило.</div>",
                        unsafe_allow_html=True)
            fig = go.Figure(go.Bar(x=mv["delta"], y=mv["label"], orientation="h",
                                   marker=dict(color=[diverging_color(v) for v in mv["delta"]]),
                                   text=[ru_num(v, 3) for v in mv["delta"]], textposition="outside",
                                   hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
            m = max(0.01, float(mv["delta"].abs().max()) * 1.5)
            fig.update_layout(height=300, xaxis=dict(range=[-m, m], title="вклад в изменение индекса"),
                              yaxis=dict(autorange="reversed"), margin=dict(l=175, r=20, t=10, b=40), bargap=0.45)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # ---------- топ-5 ----------
    section_help("Топ-5 событий дня", "Самые влиятельные события за последние 3 дня периода: сортировка по вкладу в "
                 "индекс (оценка события × вес). У каждого — ссылка на исходную новость и кнопка оценки пользы.")
    recent = snap.active[snap.active["published_at"] >= snap.as_of - pd.Timedelta(days=2)]
    recent = recent.reindex(recent["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
    news_list(recent, data, limit=5, key="home")

    with st.expander("Как читать эту страницу"):
        st.markdown(
            "- **Общий индекс** — насколько внешняя обстановка сейчас хороша или плоха для компании: "
            "−5 — очень плохо, 0 — нейтрально, +5 — очень хорошо.\n"
            "- Цвета везде одинаковые: **красный — угроза, серый — нейтрально, синий — возможность**.\n"
            "- У каждой цифры есть значок **i** или **ⓘ** — наведите или нажмите, чтобы узнать, как она посчитана.\n"
            "- Слева выберите **период** (7, 30, 90 дней или свой) и **отдел** — всё на странице пересчитается.\n"
            "- Под каждой новостью можно **оценить пользу** от 0 до 5 — так система учится.")
