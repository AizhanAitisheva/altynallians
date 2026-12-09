"""Страница 5 — Новости: поиск, фильтры и подробное объяснение каждой оценки."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

import config
from analytics.news_weighting import apply_weights
from analytics.reliability import STATUS_LABELS
from analytics.snapshot import filter_events
from digest.recommendations import assess
from utils.components import rate_widget
from utils.formatting import direction_badge, hint, risk_chips, status_badge
from utils.helpers import PageContext, event_departments
from utils.labels import HORIZON, LANG, NOVELTY, SCOPE, SIGNIFICANCE, reliability_word, ru_date, ru_num

PAGE_SIZE = 15


def _explanation_table(e) -> pd.DataFrame:
    rows = [
        ("Относится ли к компании", f"{e['relevance_score']:.2f}",
         f"правила {e['rule_score']:.2f} и модель {e['ml_score']:.2f}; учитывается, если не меньше {config.RELEVANCE_THRESHOLD}"),
        ("Направление (P)", f"{int(e['direction']):+d}", e["direction_note"]),
        ("Масштаб (D)", f"{e['direct_coefficient']:.2f}", SCOPE.get(e["scope"], e["scope"])),
        ("Сила по сферам (Σ α·R)", f"{e['weighted_risk']:.3f}",
         " + ".join(f"{config.CATEGORY_WEIGHTS[c]}×{int(e[f'risk_{c}'])}" for c in config.CATEGORIES)),
        ("Оценка события (I = P·D·Σα·R)", f"{e['impact']:+.3f}", "от −5 до +5"),
        ("Надёжность источника (Q)", f"{e['source_reliability']:.2f}", e["source_name"]),
        ("Важность для компании (V)", f"{e['significance']:.2f}", SIGNIFICANCE.get(e["significance_label"], "")),
        ("Новизна (U)", f"{e['novelty']:.2f}", NOVELTY.get(e["novelty_label"], "")),
        ("Свежесть (T)", f"{e['temporal_decay']:.3f}",
         f"прошло {e['age_days']:.0f} дн.; влияние вдвое слабеет каждые {e['half_life']:g} дн. ({HORIZON.get(e['horizon'], '')})"),
        ("Вес новости (W = Q·V·U·T)", f"{e['weight']:.4f}", ""),
        ("Поправка на повторы", f"{e['dedup_factor']:.3f}", "одна история не учитывается несколько раз"),
        ("Поправка на двойной учёт", f"{e['overlap_factor']:.2f}",
         "уже учтено в показателе «" + config.INDICATORS[e["linked_indicator"]]["label"] + "»"
         if isinstance(e["linked_indicator"], str) and e["linked_indicator"] in config.INDICATORS else "нет"),
        ("Итоговый вес", f"{e['effective_weight']:.4f}", "W × поправки"),
        ("Вклад в индекс (C = I × вес)", f"{e['contribution']:+.4f}", ""),
        ("Достоверность (R)", f"{e['reliability']:.3f}",
         f"0,5×источник {e['source_reliability']:.2f} + 0,3×подтверждения {e['confirmation']:.2f} + "
         f"0,2×полнота {e['completeness']:.2f} · {STATUS_LABELS.get(e['reliability_status'])}"),
    ]
    return pd.DataFrame(rows, columns=["Что", "Значение", "Откуда"])


def render(ctx: PageContext) -> None:
    data, snap = ctx.data, ctx.snap
    st.markdown(hint("Каждая новость автоматически оценена: <b>хорошо или плохо</b> для компании, насколько сильно "
                     "(от −5 до +5), какие отделы затрагивает и что стоит проверить. Самые важные — сверху."),
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns([2.2, 1, 1, 1])
    query = c1.text_input("Поиск по новостям", placeholder="например: снег, роялти, тариф, кар …")
    sort = c2.selectbox("Сортировка", ["Сначала важные", "Сначала новые", "Сначала надёжные", "По вкладу в индекс"])
    sentiment = c3.multiselect("Влияние", ["Плохо", "Нейтрально", "Хорошо"], placeholder="все")
    show_irrel = c4.toggle("Показать нерелевантные", value=False,
                           help="Новости, не относящиеся к компании (спорт, развлечения). В индексе не учитываются.")

    ev = filter_events(data.events, data.dept_impacts, ctx.sources, ctx.categories, ctx.departments, query)
    ev = ev[(ev["published_at"] >= pd.Timestamp(ctx.start)) & (ev["published_at"] <= pd.Timestamp(ctx.end))]
    overlap = set(snap.indicators.dropna(subset=["impact_score"])["indicator_id"])
    ev = apply_weights(ev, snap.as_of, overlap)
    if not show_irrel:
        ev = ev[ev["relevant"] == 1]
    if sentiment:
        ev = ev[ev["direction"].map({-1: "Плохо", 0: "Нейтрально", 1: "Хорошо"}).isin(sentiment)]
    key = {"Сначала важные": ev["impact"].abs() + ev["magnitude"] * 1e-3, "По вкладу в индекс": ev["contribution"].abs(),
           "Сначала новые": ev["published_at"].astype("int64"), "Сначала надёжные": ev["reliability"]}[sort]
    ev = ev.loc[key.sort_values(ascending=False).index]

    n = len(ev)
    pages = max(1, (n + PAGE_SIZE - 1) // PAGE_SIZE)
    c1, c2 = st.columns([1, 5])
    page = c1.number_input(f"Страница (из {pages})", 1, pages, 1) if pages > 1 else 1
    c2.markdown(f'<div class="note" style="margin-top:30px">Найдено новостей: {n}. Оранжевая рамка — важное событие '
                f'(оценка по модулю от {config.ATTENTION_THRESHOLD:g}).</div>', unsafe_allow_html=True)
    for _, e in ev.iloc[(page - 1) * PAGE_SIZE: page * PAGE_SIZE].iterrows():
        cls = "neg" if e["direction"] < 0 else "pos" if e["direction"] > 0 else ""
        if abs(e["impact"]) >= config.ATTENTION_THRESHOLD:
            cls += " hi"
        deps = event_departments(data, e["event_id"])
        a = assess(e) if e["relevant"] else {"action": "Ничего не нужно — новость не касается компании.", "caveat": ""}
        crit = ""
        if e["impact"] <= config.CRITICAL_NEGATIVE_THRESHOLD:
            crit = '<span class="aa-badge b-neg">Критично</span> '
        elif e["impact"] >= config.SIGNIFICANT_POSITIVE_THRESHOLD:
            crit = '<span class="aa-badge b-pos">Большая возможность</span> '
        elif abs(e["impact"]) >= config.ATTENTION_THRESHOLD:
            crit = '<span class="aa-badge b-demo">Важно</span> '
        st.markdown(f"""
<div class="ncard {cls}">
  <div class="h">{crit}{html.escape(e['title'])}</div>
  <div class="m">{html.escape(e['source_name'])} · {ru_date(e['published_at'])} · {LANG.get(e['language'], '')} ·
    <a href="{html.escape(e['url'])}" target="_blank">ссылка на источник</a> · {status_badge(e['data_status'])}</div>
  <div>{direction_badge(e['direction'])} &nbsp;Оценка: <b>{ru_num(e['impact'])}</b> из ±5 &nbsp;·&nbsp;
   Достоверность: <b>{reliability_word(e['reliability'])}</b> ({html.escape(STATUS_LABELS.get(e['reliability_status'], ''))})</div>
  <div style="margin-top:6px">Сферы риска (0–5): {risk_chips(e)}</div>
  <div class="x"><b>Кого касается:</b> {html.escape(', '.join(deps['department'].head(5)) or '—')}</div>
  <div class="x"><b>Почему такая оценка:</b> {html.escape(e['explanation'])}</div>
  <div class="x"><b>Что сделать:</b> {html.escape(a['action'])}{(' <i>(' + html.escape(a['caveat']) + ')</i>') if a['caveat'] else ''}</div>
</div>""", unsafe_allow_html=True)
        rate_widget(e["news_id"], f"nf_{e['news_id']}", ctx.department)
        with st.expander("Подробный расчёт"):
            st.markdown(f"**Полный текст:** {e['text']}")
            st.dataframe(_explanation_table(e), hide_index=True, width="stretch")
            sig = e["signals"]
            st.markdown(f"**Признаки** — темы: {', '.join(sig.get('topics', [])) or '—'}; места: "
                        f"{', '.join(sig.get('locations', [])) or '—'}; посторонние темы: "
                        f"{', '.join(sig.get('negative_context', [])) or '—'}")
            if not deps.empty:
                st.markdown("**Насколько касается каждого отдела (0–1) и почему**")
                st.dataframe(deps[["department", "coefficient", "explanation"]].rename(
                    columns={"department": "Отдел", "coefficient": "Связь", "explanation": "Почему"}),
                    hide_index=True, width="stretch")
            peers = data.events[(data.events["cluster_id"] == e["cluster_id"]) & (data.events["event_id"] != e["event_id"])]
            if not peers.empty:
                st.markdown("**Другие сообщения об этом же событии:** " + "; ".join(
                    f"{t} ({s}, {NOVELTY.get(nl, nl)})" for t, s, nl in
                    zip(peers["title"], peers["source_name"], peers["novelty_label"])))
