"""Страница 7 — Обратная связь: «Учится ли система и кому она полезна?»"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from analytics import feedback as F
from utils.components import section_help
from utils.formatting import C, hint, kpi
from utils.helpers import PageContext
from utils.labels import ru_num


def render(ctx: PageContext) -> None:
    data = ctx.data
    fb_all = F.load()
    st.markdown(hint("Сотрудники оценивают пользу каждой новости от 0 до 5 — в дайджесте (кнопки 0–5) или на "
                     "дашборде («Оценить пользу»). <b>0</b> — не касается компании; <b>1–2</b> — касается отрасли или "
                     "региона в целом; <b>3</b> — заметно влияет на отделы; <b>4</b> — нужна реакция руководства; "
                     "<b>5</b> — может остановить работу. Оценка 3 и выше считается «полезно»."), unsafe_allow_html=True)
    if fb_all.empty:
        st.info("Пока нет ни одной оценки.")
        return
    fb = fb_all[(fb_all["week_start"] >= pd.Timestamp(ctx.start) - pd.Timedelta(days=6)) &
                (fb_all["week_start"] <= pd.Timestamp(ctx.end))]
    if ctx.department:
        fb = fb[fb["department_id"] == ctx.department]
    if (fb_all["source"] == "demo").any():
        st.markdown("<div class='warnbox'>Часть оценок — <b>демо-оценки</b> (смоделированы для показа). Реальные "
                    "оценки сотрудников добавляются к ним и помечаются как «сотрудник».</div>", unsafe_allow_html=True)
    q = F.weekly_quality(fb) if not fb.empty else pd.DataFrame()
    c = st.columns(4)
    c[0].markdown(kpi("Оценок за период", str(len(fb)), f"всего в системе: {len(fb_all)}",
                      help="Сколько раз сотрудники оценили новости за выбранный период."), unsafe_allow_html=True)
    c[1].markdown(kpi("Доля «полезно»", f"{fb['useful'].mean() * 100:.0f}%" if len(fb) else "—", "оценки 3–5",
                      help="Доля оценок 3 и выше."), unsafe_allow_html=True)
    last_f1 = q["f1"].dropna().iloc[-1] if not q.empty and q["f1"].notna().any() else None
    first_f1 = q["f1"].dropna().iloc[0] if not q.empty and q["f1"].notna().any() else None
    c[2].markdown(kpi("Качество модели (F1)", ru_num(last_f1, 2, False) if last_f1 is not None else "—",
                      f"в первую неделю: {ru_num(first_f1, 2, False)}" if first_f1 is not None else "мало оценок",
                      help="Насколько прогноз системы «полезно / не полезно» совпадает с оценками сотрудников. "
                           "1 — идеально, 0 — не совпадает. Считается по неделям."), unsafe_allow_html=True)
    c[3].markdown(kpi("Отделов оценивают", str(fb["department_id"].nunique()) if len(fb) else "0",
                      "пилот: финансы, закупки, сообщества, производство, юристы",
                      help="Пилотные отделы получают ежедневный дайджест с кнопками оценки."), unsafe_allow_html=True)
    if fb.empty:
        st.info("За выбранный период оценок нет.")
        return

    left, right = st.columns(2)
    with left:
        section_help("Доля «полезно» по отделам и неделям",
                     "Цвет клетки — доля оценок 3–5 в этом отделе за неделю; число — сколько было оценок.")
        g = F.by_department_week(fb)
        g["dept"] = g["department_id"].map(lambda d: config.DEPARTMENTS.get(d, {}).get("name", "Руководство (дайджест)"))
        piv = g.pivot(index="dept", columns="week_start", values="useful_share")
        cnt = g.pivot(index="dept", columns="week_start", values="n")
        fig = go.Figure(go.Heatmap(z=piv.values * 100, x=[f"{w:%d.%m}" for w in piv.columns], y=piv.index,
                                   colorscale=[[0, "#F3F3F1"], [0.5, C["yellow"]], [1, C["orange"]]], zmin=0, zmax=100,
                                   text=cnt.fillna(0).astype(int).values, texttemplate="%{text}",
                                   colorbar=dict(title="% полезно"),
                                   hovertemplate="%{y}, неделя с %{x}: %{z:.0f}% полезно<extra></extra>"))
        fig.update_layout(height=330, margin=dict(l=230), xaxis=dict(title="неделя (с понедельника)", type="category"),
                          yaxis=dict(type="category"))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        section_help("Качество модели по неделям", "F1 — совпадение прогноза системы («полезно», если её оценка 3+) с "
                     "оценками сотрудников. Столбики — число оценок за неделю. Если F1 растёт, система учится.")
        fig = go.Figure(go.Scatter(
            x=[f"{w:%d.%m}" for w in q["week_start"]], y=q["f1"], name="F1", mode="lines+markers+text",
            line=dict(color=C["orange"], width=3), marker=dict(size=9),
            text=[f"n={n}" for n in q["n"]], textposition="top center", textfont=dict(size=11, color=C["charcoal_2"]),
            hovertemplate="неделя с %{x}: F1 = %{y:.2f}<extra></extra>"))
        fig.update_layout(height=330, yaxis=dict(title="F1 (0 — плохо, 1 — идеально)", range=[0, 1.12]),
                          xaxis=dict(title="неделя (с понедельника)", type="category"), showlegend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.markdown("<div class='note'>Подпись n — сколько оценок было за неделю. При малом числе оценок F1 скачет — "
                    "это нормально.</div>", unsafe_allow_html=True)

    left, right = st.columns([1.2, 1])
    with left:
        section_help("Что чаще отмечают как «не полезно»", "Темы новостей с наибольшей долей оценок 0–2. По ним "
                     "система будет снижать вес или отбрасывать похожие новости после дообучения.")
        t = F.not_useful_topics(fb, data.events)
        st.dataframe(t, hide_index=True, width="stretch", column_config={
            "Доля «не полезно»": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    with right:
        section_help("Дообучение модели", "Оценка 0 превращается в пример «не относится к компании», 1–5 — в пример "
                     "«относится». Эти примеры добавляются к обучающей выборке модели релевантности, после чего данные "
                     "пересчитываются.")
        st.markdown(f"Оценок, готовых для обучения: **{fb_all['news_id'].nunique()}** новостей.")
        if st.button("Дообучить модель на оценках и пересчитать"):
            from processing.relevance import get_relevance_model
            from utils.helpers import refresh

            n = F.export_training_examples(data.events)
            get_relevance_model.cache_clear()
            refresh()
            st.success(f"Готово: добавлено {n} примеров, данные пересчитаны.")
            st.rerun()
        st.caption("Дообучение также можно запускать по расписанию раз в неделю.")

    with st.expander("Последние оценки"):
        last = fb.sort_values("created_at", ascending=False).head(30).merge(
            data.events.drop_duplicates("news_id")[["news_id", "title"]], on="news_id", how="left")
        st.dataframe(pd.DataFrame({
            "Когда": pd.to_datetime(last["created_at"]).dt.strftime("%d.%m.%Y"),
            "Отдел": last["department_id"].map(lambda d: config.DEPARTMENTS.get(d, {}).get("name", "Руководство")),
            "Новость": last["title"], "Оценка": last["rating"], "Прогноз системы": last["model_score"],
            "Кто": last["source"].map({"demo": "демо", "user": "сотрудник"})}), hide_index=True, width="stretch")
