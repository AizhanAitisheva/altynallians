"""Страница 4 — Социум: «Растёт ли напряжённость вокруг рудника?»"""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from analytics.social import daily_stats, tension_summary
from utils.components import news_list, section_help
from utils.formatting import C, hint, kpi, status_badge
from utils.helpers import PageContext
from utils.labels import ru_date

TONE = {1: ("🔵", "позитив"), -1: ("🔴", "негатив"), 0: ("⚪", "нейтрально")}


def render(ctx: PageContext) -> None:
    data, snap = ctx.data, ctx.snap
    posts = data.social
    if posts.empty:
        st.info("Нет данных из соцсетей. Подключите публичные аккаунты в настройках сбора.")
        return
    stats_all = daily_stats(posts, end=ctx.end)
    stats = stats_all[stats_all["date"] >= pd.Timestamp(ctx.start)]
    period_posts = posts[(posts["published_at"] >= pd.Timestamp(ctx.start)) & (posts["published_at"] <= pd.Timestamp(ctx.end))]
    summ = tension_summary(stats, period_posts)
    st.markdown(hint("Упоминания компании и рудника в СМИ и публичных аккаунтах соцсетей Таласа. "
                     "<b>Коридор нормы</b> — обычное число упоминаний в день; если линия выходит выше коридора, день "
                     "подсвечивается как всплеск."), unsafe_allow_html=True)

    level_color = {"negative": C["negative"], "positive": C["positive"], "neutral": C["charcoal_2"]}[summ["tone"]]
    c = st.columns(4)
    c[0].markdown(kpi("Напряжённость", summ["level"].capitalize(), summ["text"], level_color,
                      help="Высокая — есть всплеск и больше половины публикаций негативные; «растёт» — доля негатива "
                           "выросла больше чем на 10 п.п. к прошлой неделе или был всплеск."), unsafe_allow_html=True)
    c[1].markdown(kpi("Упоминаний за период", str(len(period_posts)), f"в среднем {len(period_posts) / max(1, len(stats)):.1f} в день",
                      help="Публикации, где упоминается компания, Джеруй или рудник."), unsafe_allow_html=True)
    neg_share = (period_posts["tone"] < 0).mean() if len(period_posts) else float("nan")
    c[2].markdown(kpi("Доля негатива", f"{neg_share * 100:.0f}%" if pd.notna(neg_share) else "—",
                      "публикаций с недовольством или требованиями", C["negative"] if neg_share > 0.4 else None,
                      help="Тон определяется по словам: «требуем», «недовольны», «протест» — негатив; «спасибо», "
                           "«помогли», «построили» — позитив."), unsafe_allow_html=True)
    c[3].markdown(kpi("Дней со всплеском", str(int(stats["spike"].sum())), "выше коридора нормы",
                      C["negative"] if stats["spike"].any() else None,
                      help=f"Норма — среднее за предыдущие {config.SOCIAL['baseline_days']} дней; коридор ± "
                           f"{config.SOCIAL['band_sigma']:g} обычных разброса."), unsafe_allow_html=True)

    section_help("Упоминания по дням", f"Столбики — число публикаций за день (красная часть — негативные). Серая "
                 f"область — коридор нормы (жёлтая область): среднее за {config.SOCIAL['baseline_days']} предыдущих дней ± "
                 f"{config.SOCIAL['band_sigma']:g} обычных разброса. Жёлтые точки — дни выше коридора.")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(stats["date"]) + list(stats["date"][::-1]),
                             y=list(stats["upper"]) + list(stats["lower"][::-1]), fill="toself", mode="lines",
                             fillcolor="rgba(252,176,24,0.18)", line=dict(width=0), name="Коридор нормы", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=stats["date"], y=stats["mentions"] - stats["negative"], name="Остальные",
                         marker_color="#C9C9C5", hovertemplate="%{x|%d.%m}: %{y}<extra>нейтральные и позитивные</extra>"))
    fig.add_trace(go.Bar(x=stats["date"], y=stats["negative"], name="Негативные", marker_color=C["negative"],
                         hovertemplate="%{x|%d.%m}: %{y}<extra>негативные</extra>"))
    fig.add_trace(go.Scatter(x=stats["date"], y=stats["norm"], name="Норма", line=dict(color=C["charcoal"], dash="dot", width=1.5),
                             hovertemplate="%{x|%d.%m}: норма %{y:.1f}<extra></extra>"))
    sp = stats[stats["spike"]]
    fig.add_trace(go.Scatter(x=sp["date"], y=sp["mentions"] + 0.8, mode="markers", name="Всплеск",
                             marker=dict(color=C["yellow"], size=12, line=dict(color=C["orange"], width=2)),
                             hovertemplate="%{x|%d.%m}: всплеск<extra></extra>"))
    fig.update_layout(barmode="stack", height=340, bargap=0.25, xaxis=dict(tickformat="%d.%m"),
                      yaxis=dict(title="публикаций в день"))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([1, 1.3])
    with left:
        section_help("Главные темы обсуждений", "Тема публикации определяется по ключевым словам. Длина — число "
                     "публикаций, цвет — доля негатива.")
        if period_posts.empty:
            st.info("Нет публикаций за период.")
        else:
            g = period_posts.groupby("topic").agg(n=("post_id", "size"), neg=("tone", lambda s: (s < 0).mean()))
            g = g.sort_values("n", ascending=True)
            fig = go.Figure(go.Bar(x=g["n"], y=g.index, orientation="h",
                                   marker=dict(color=g["neg"], colorscale=[[0, "#C9C9C5"], [1, C["negative"]]],
                                               cmin=0, cmax=1, colorbar=dict(title="негатив", tickformat=".0%")),
                                   customdata=g["neg"] * 100,
                                   hovertemplate="%{y}: %{x} публикаций, негатив %{customdata:.0f}%<extra></extra>"))
            fig.update_layout(height=320, margin=dict(l=160), xaxis=dict(title="публикаций"), bargap=0.4)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        section_help("Примеры публикаций", "Последние публикации за период; сначала негативные, потом остальные.")
        ex = period_posts.sort_values(["tone", "published_at"], ascending=[True, False]).head(8)
        for _, p in ex.iterrows():
            icon, word = TONE[int(p["tone"])]
            st.markdown(f"<div class='ncard {'neg' if p['tone'] < 0 else 'pos' if p['tone'] > 0 else ''}'>"
                        f"<div class='x' style='margin-top:0'>{icon} «{html.escape(p['text'])}»</div>"
                        f"<div class='m'>{html.escape(p['platform'])} · {ru_date(p['published_at'])} · {word} · "
                        f"тема: {html.escape(p['topic'])} · <a href='{html.escape(p['url'])}' target='_blank'>источник ↗</a> "
                        f"{status_badge(p['data_status'])}</div></div>", unsafe_allow_html=True)

    section_help("Новости СМИ об обществе и кадрах", "Новости со сферой «Общество и кадры» больше 0.")
    ev = snap.active[snap.active["risk_social"] > 0]
    ev = ev.reindex(ev["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
    news_list(ev, data, limit=5, key="soc")
