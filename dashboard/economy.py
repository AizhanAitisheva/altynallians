"""Страница 2 — Экономика: «Как рынок влияет на выручку и затраты?»"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from utils.components import news_list, section_help
from utils.formatting import C, diverging_color, hint, kpi, zone_color
from utils.helpers import PageContext, in_period
from utils.labels import DATA_STATUS, ru_date, ru_num

ECON = ["gold_price", "usd_kgs", "diesel_price", "electricity_tariff"]
WHY = {
    "gold_price": "Выручка компании — продажа золота. Дороже золото → больше выручка.",
    "usd_kgs": "Золото продаётся за доллары, а часть затрат — в сомах; но импорт оборудования дорожает. "
               "В сумме дорогой доллар скорее плюс.",
    "diesel_price": "Топливо для самосвалов и экскаваторов — заметная статья затрат. Дороже дизель → выше затраты.",
    "electricity_tariff": "Фабрика и рудник потребляют много электроэнергии. Выше тариф → выше затраты.",
}


def _norm_words(z) -> str:
    if pd.isna(z):
        return "нет данных"
    if abs(z) < 1:
        return "в пределах нормы"
    return ("выше обычного" if z > 0 else "ниже обычного") + (" — сильно" if abs(z) >= 2 else "")


def render(ctx: PageContext) -> None:
    snap, data = ctx.snap, ctx.data
    ind = snap.indicators.set_index("indicator_id")
    total_w = snap.combined.total_weight or 1.0
    st.markdown(hint("Здесь рыночные показатели, от которых зависят <b>выручка</b> (цена золота, курс) и <b>затраты</b> "
                     "(дизель, электроэнергия). «Отклонение от нормы» показывает, насколько значение необычно: "
                     "0 — как обычно, ±2 — заметно, ±3 и больше — очень сильно."), unsafe_allow_html=True)

    section_help("Показатели и их вклад в индекс",
                 "Для каждого показателя: значение сравнивается со средним за последние месяцы "
                 "(Z = (значение − среднее) / обычный разброс). Оценка влияния E = 5·tanh(направление·Z/2) — от −5 до +5. "
                 "Вклад в индекс = E × вес показателя / общий вес всех данных.")
    cols = st.columns(4)
    contrib = {}
    for col, k in zip(cols, ECON):
        r = ind.loc[k]
        c = (r["impact_score"] * r["effective_weight"] / total_w) if pd.notna(r["impact_score"]) else float("nan")
        contrib[k] = c
        col.markdown(kpi(config.INDICATORS[k]["label"], ru_num(r["value"], 2, False),
                         f"{config.INDICATORS[k]['unit']} · за месяц "
                         f"{ru_num(r['pct_change_30d'], 1) + '%' if pd.notna(r['pct_change_30d']) else '—'}<br>"
                         f"отклонение от нормы: <b>{ru_num(r['z_score'], 1)}</b> — "
                         f"<span style='color:{zone_color(r['impact_score'])}'>{_norm_words(r['z_score'])}</span><br>"
                         f"вклад в индекс: <b>{ru_num(c, 3)}</b> · {DATA_STATUS.get(r['data_status'], '')}",
                         help=WHY[k]), unsafe_allow_html=True)

    left, right = st.columns([1.7, 1])
    with left:
        section_help("Динамика", "Линия — значение по дням. Серая полоса — обычный диапазон (среднее ± один обычный "
                     "разброс за базовый период). Для наглядности показано не меньше 90 дней.")
        key = st.radio("Показатель", ECON, horizontal=True, format_func=lambda k: config.INDICATORS[k]["label"],
                       label_visibility="collapsed", key="econ_ind")
        spec = config.INDICATORS[key]
        h = data.indicator_history[data.indicator_history["indicator_id"] == key].copy()
        h["obs_date"] = pd.to_datetime(h["obs_date"])
        lo = min(pd.Timestamp(ctx.start), pd.Timestamp(ctx.end) - pd.Timedelta(days=89))
        h = h[(h["obs_date"] >= lo) & (h["obs_date"] <= pd.Timestamp(ctx.end))]
        r = ind.loc[key]
        fig = go.Figure()
        if pd.notna(r["baseline_mean"]):
            fig.add_hrect(y0=r["baseline_mean"] - r["baseline_std"], y1=r["baseline_mean"] + r["baseline_std"],
                          fillcolor="rgba(167,167,167,0.16)", line_width=0)
            fig.add_hline(y=r["baseline_mean"], line=dict(color="#9E9E99", dash="dot", width=1),
                          annotation_text="обычный уровень", annotation_position="top left")
        fig.add_vrect(x0=pd.Timestamp(ctx.start), x1=pd.Timestamp(ctx.end), fillcolor="rgba(252,176,24,0.08)", line_width=0)
        fig.add_trace(go.Scatter(x=h["obs_date"], y=h["value"], line=dict(color=C["orange"], width=2.4),
                                 hovertemplate="%{x|%d.%m.%Y}: %{y:,.2f}<extra></extra>"))
        demo = " · ДЕМО-ДАННЫЕ" if (h["data_status"] == "demo").any() else ""
        fig.update_layout(height=330, title=f"{spec['label']}, {spec['unit']}{demo}", showlegend=False,
                          xaxis=dict(tickformat="%d.%m"), yaxis=dict(title=spec["unit"]))
        st.plotly_chart(fig, width="stretch")
        st.markdown(f"<div class='note'>{WHY[key]} Жёлтым выделен выбранный период.</div>", unsafe_allow_html=True)
    with right:
        section_help("Вклад каждого показателя в индекс",
                     "Сколько пунктов индекса даёт показатель сейчас: красный — тянет вниз, синий — вверх.")
        s = pd.Series(contrib)
        fig = go.Figure(go.Bar(x=s.values, y=[config.INDICATORS[k]["label"] for k in s.index], orientation="h",
                               marker=dict(color=[diverging_color(v) for v in s.values]),
                               text=[ru_num(v, 3) for v in s.values], textposition="outside",
                               hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
        m = max(0.05, float(s.abs().max()) * 1.5)
        fig.update_layout(height=330, xaxis=dict(range=[-m, m], title="пунктов индекса"), margin=dict(l=210),
                          yaxis=dict(autorange="reversed"), bargap=0.45)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        usd = config.INDICATORS["usd_kgs"]["exposure"]
        st.markdown(f"<div class='note'>Курс доллара: выручка в $ ({ru_num(usd['usd_revenue'])}), затраты в сомах "
                    f"({ru_num(usd['local_costs_kgs'])}), импорт в $ ({ru_num(usd['imported_inputs_usd'])}) → итог "
                    f"{ru_num(sum(usd.values()))}. Для финансов курс — плюс, для закупок — минус.</div>",
                    unsafe_allow_html=True)

    section_help("Связанные новости", "Новости, где затронута экономика (оценка по сфере «Экономика» больше 0), "
                 "сортировка по вкладу в индекс.")
    ev = snap.active[snap.active["risk_economic"] > 0]
    ev = ev.reindex(ev["contribution"].abs().sort_values(ascending=False).index).drop_duplicates("cluster_id")
    news_list(ev, data, limit=6, key="econ")
