"""Страница 2 — Риски по пяти сферам."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from utils.formatting import C, diverging_color, hint, section
from utils.helpers import PageContext
from utils.labels import DIRECTION, ru_num


def _level(v) -> str:
    if pd.isna(v):
        return "нет данных"
    return "низкий" if v < 1.5 else "заметный" if v < 3 else "высокий" if v < 4 else "критический"


def render(ctx: PageContext) -> None:
    snap = ctx.snap
    cats = snap.categories
    st.markdown(hint("Все новости делятся на пять сфер. Для каждой показан <b>уровень риска от 0 до 5</b> "
                     "и сколько событий были плохими или хорошими для компании."), unsafe_allow_html=True)
    cols = st.columns(5)
    for col, (_, r) in zip(cols, cats.iterrows()):
        v = r["intensity"]
        col.markdown(
            f'<div class="kpi" style="border-top-color:{config.CATEGORY_COLORS[r["category"]]}">'
            f'<div class="l">{r["label"]}</div><div class="v">{"—" if pd.isna(v) else ru_num(v, 1, False)}'
            f'<span style="font-size:14px;color:{C["muted"]}"> из 5</span></div>'
            f'<div class="d">уровень: <b>{_level(v)}</b><br>событий {r["n_events"]}: '
            f'▼ {r["n_negative"]} плохих · ▲ {r["n_positive"]} хороших</div></div>',
            unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown(section("Профиль рисков"), unsafe_allow_html=True)
        r = cats["intensity"].fillna(0).tolist()
        fig = go.Figure(go.Scatterpolar(r=r + r[:1], theta=cats["label"].tolist() + cats["label"].tolist()[:1],
                                        fill="toself", fillcolor="rgba(224,112,30,0.18)",
                                        line=dict(color=C["orange"], width=2), name="Уровень",
                                        hovertemplate="%{theta}: %{r:.1f} из 5<extra></extra>"))
        fig.update_layout(height=340, polar=dict(radialaxis=dict(range=[0, 5], gridcolor=C["grid"]),
                                                 angularaxis=dict(gridcolor=C["grid"])), showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.markdown('<div class="note">Чем дальше точка от центра, тем выше риск в этой сфере.</div>',
                    unsafe_allow_html=True)
    with right:
        st.markdown(section("Какая сфера сильнее всего тянет индекс"), unsafe_allow_html=True)
        fig = go.Figure(go.Bar(x=cats["label"], y=cats["contribution"],
                               marker=dict(color=[diverging_color(v) for v in cats["contribution"]]),
                               text=[ru_num(v, 3) if pd.notna(v) else "" for v in cats["contribution"]],
                               textposition="outside", hovertemplate="%{x}: %{y:+.3f}<extra></extra>"))
        fig.update_layout(height=340, yaxis=dict(title="вклад в индекс новостей"), bargap=0.55)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.markdown('<div class="note">Красный столбик — сфера ухудшает обстановку, синий — улучшает. '
                    'Сумма столбиков равна оценке по новостям.</div>', unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.markdown(section("Плохие и хорошие события по сферам"), unsafe_allow_html=True)
        fig = go.Figure()
        fig.add_trace(go.Bar(y=cats["label"], x=-cats["n_negative"], orientation="h", name="▼ Плохие",
                             marker_color=C["negative"], customdata=cats["n_negative"],
                             hovertemplate="%{y}: плохих %{customdata}<extra></extra>"))
        fig.add_trace(go.Bar(y=cats["label"], x=cats["n_positive"], orientation="h", name="▲ Хорошие",
                             marker_color=C["positive"], hovertemplate="%{y}: хороших %{x}<extra></extra>"))
        m = max(1, int(cats[["n_negative", "n_positive"]].max().max()))
        step = max(1, m // 4)
        fig.update_layout(barmode="relative", height=300, bargap=0.45, yaxis=dict(autorange="reversed"),
                          margin=dict(l=170), xaxis=dict(range=[-m - 1, m + 1], title="количество событий",
                                                         tickvals=list(range(-m, m + 1, step)),
                                                         ticktext=[str(abs(v)) for v in range(-m, m + 1, step)]))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown(section("Как менялся уровень риска"), unsafe_allow_html=True)
        fig = go.Figure()
        for c in config.CATEGORIES:
            fig.add_trace(go.Scatter(x=snap.history["index_date"], y=snap.history[f"intensity_{c}"],
                                     name=config.CATEGORY_LABELS[c], line=dict(color=config.CATEGORY_COLORS[c], width=2),
                                     hovertemplate="%{x|%d.%m}: %{y:.1f}<extra>" + config.CATEGORY_LABELS[c] + "</extra>"))
        fig.update_layout(height=300, yaxis=dict(title="уровень (0–5)", rangemode="tozero"), hovermode="x unified",
                          xaxis=dict(tickformat="%d.%m"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    st.markdown(section("Новости по выбранной сфере"), unsafe_allow_html=True)
    cat = st.radio("Сфера", config.CATEGORIES, format_func=lambda c: config.CATEGORY_LABELS[c],
                   horizontal=True, label_visibility="collapsed")
    ev = snap.active[snap.active[f"risk_{cat}"] > 0].copy()
    if ev.empty:
        st.info("В этой сфере нет событий за выбранный период.")
        return
    ev["category_weight"] = ev[f"risk_{cat}"] * ev["effective_weight"]
    ev = ev.sort_values("category_weight", ascending=False)
    tbl = pd.DataFrame({"Событие": ev["title"], "Дата": ev["published_at"].dt.strftime("%d.%m.%Y"),
                        "Риск в сфере (0–5)": ev[f"risk_{cat}"].astype(int),
                        "Влияние": ev["direction"].map(DIRECTION),
                        "Оценка (−5…+5)": ev["impact"].round(2),
                        "Источник": ev["source_name"], "Ссылка": ev["url"]})
    st.dataframe(tbl, hide_index=True, width="stretch",
                 column_config={"Ссылка": st.column_config.LinkColumn("Ссылка", display_text="открыть"),
                                "Оценка (−5…+5)": st.column_config.NumberColumn(format="%+.2f")})
