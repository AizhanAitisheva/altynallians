"""Страница 7 — Как это работает: методика, настройки, источники, проверка качества."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
from collectors.source_registry import SOURCES
from utils.formatting import section
from utils.helpers import PageContext
from utils.labels import ACCESS, HORIZON, SCOPE, SOURCE_TYPE

MODEL_NAMES = {"relevance (rules + ML)": "Определение, касается ли новость компании",
               "direction (company perspective)": "Определение «хорошо / плохо для компании»",
               "relevance ML (TF-IDF + LogReg)": "Обучаемая модель релевантности (отдельно)",
               "forecast EWMA": "Прогноз: сглаживание", "forecast Regression": "Прогноз: регрессия"}
METRIC_NAMES = {"accuracy": "точность", "precision": "доля верных «да»", "recall": "полнота", "f1": "F1",
                "macro_f1": "F1 (среднее)", "MAE_test": "средняя ошибка", "RMSE_test": "ошибка (RMSE)",
                "MAE_naive_test": "ошибка «завтра = сегодня»", "RMSE_naive_test": "RMSE «завтра = сегодня»",
                "R2_train": "R² на обучении", "n_train": "дней для обучения", "n_test": "дней для проверки",
                "status": "статус"}


def render(ctx: PageContext) -> None:
    data = ctx.data
    st.markdown(section("Коротко о том, как считается индекс"), unsafe_allow_html=True)
    st.markdown("""
1. **Сбор.** Система собирает новости и внешние показатели: цену золота, курс, тарифы, погоду, дороги.
2. **Отбор.** Новости, которые не касаются компании (спорт, развлечения), отбрасываются.
3. **Оценка новости.** Для каждой новости определяется:
   - хорошо это или плохо **именно для компании**. Например, рост зарплат на рынке для работодателя — минус;
   - насколько близко событие: Джеруй, Таласская область, вся страна или мировой рынок;
   - какие из пяти сфер затронуты и насколько сильно (0–5).
4. **Вес новости.** Больше весят свежие новости, официальные и подтверждённые источники, события, которые касаются многих отделов. Повторы одной истории не учитываются дважды.
5. **Показатели.** Каждое значение сравнивается с обычным уровнем: сильное отклонение в плохую сторону даёт минус.
6. **Индекс** — средневзвешенная оценка всех новостей и показателей по шкале от −5 до +5. Для каждого отдела считается своя оценка.
""")
    st.markdown('<div class="warnbox">Все коэффициенты — стартовые экспертные допущения. Их нужно проверить на '
                'реальной истории и с участием специалистов компании. Система подсказывает, но не принимает решения.</div>',
                unsafe_allow_html=True)

    with st.expander("🔢 Формулы (для аналитиков)"):
        st.markdown(r"""
| Шаг | Формула | Пояснение |
|---|---|---|
| Оценка события | $I_i = P_i \cdot D_i \cdot \sum_c \alpha_c R_{ic}$ | P — направление (−1/0/+1), D — близость (0–1), R — сила по сфере (0–5), α — вес сферы |
| Вес новости | $W_i = Q_i \cdot V_i \cdot U_i \cdot T_i$, $T_i = 2^{-t_i/H}$ | надёжность × важность × новизна × свежесть |
| Без двойного учёта | $W^{eff}_i = W_i \cdot s \cdot o$ | s — повторы одной истории, o = 0,5 если уже учтено в показателе |
| Показатель | $Z=(X-\mu)/\sigma$, $E = 5\tanh(d\,Z/2)$ | отклонение от нормы → оценка от −5 до +5 |
| Индекс компании | $I_t = \dfrac{\sum I_i W_i + \sum E_k W^{ext}_k}{\sum W_i + \sum W^{ext}_k}$ | средневзвешенное; нет данных → «недостаточно данных» |
| Индекс отдела | $I_j = \dfrac{\sum I_i W_i M_{ij} + \sum E_{kj} W^{ext}_k M_{kj}}{\sum W_i M_{ij} + \sum W^{ext}_k M_{kj}}$ | M — насколько событие касается отдела |
| Достоверность | $R_i = 0{,}5Q_i + 0{,}3C_i + 0{,}2F_i$ | источник, подтверждения, полнота; это не вероятность |
| Прогноз | $\hat I_{t+1} = \lambda I_t + (1-\lambda)\hat I_t$ и регрессия | проверка по времени: обучение на прошлом, проверка на будущем |
""")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(section("Вес каждой сферы"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({"Сфера": [config.CATEGORY_LABELS[c] for c in config.CATEGORIES],
                                   "Вес": [config.CATEGORY_WEIGHTS[c] for c in config.CATEGORIES]}),
                     hide_index=True, width="stretch")
        st.markdown(section("Надёжность источников"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([(SOURCE_TYPE.get(k, k), v) for k, v in config.SOURCE_RELIABILITY.items()],
                                  columns=["Тип источника", "Надёжность (0–1)"]), hide_index=True, width="stretch")
    with c2:
        st.markdown(section("Как быстро новость «устаревает»"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([(HORIZON.get(k, k), v) for k, v in config.HALF_LIFE_DAYS.items()],
                                  columns=["Тип новости", "Влияние вдвое слабее через, дней"]),
                     hide_index=True, width="stretch")
        st.markdown(section("Близость события к компании"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([(SCOPE.get(k, k), v) for k, v in config.DIRECT_IMPACT.items()],
                                  columns=["Где произошло", "Коэффициент (0–1)"]), hide_index=True, width="stretch")

    st.markdown(section("Проверка качества (этот расчёт)"), unsafe_allow_html=True)
    v = data.validation.copy()
    v = pd.DataFrame({"Модель": v["model"].map(lambda m: MODEL_NAMES.get(m, m)),
                      "Метрика": v["metric"].map(lambda m: METRIC_NAMES.get(m, m)),
                      "Значение": v["value"].round(3), "Примеров": v["n_samples"]})
    st.dataframe(v, hide_index=True, width="stretch")
    st.markdown('<div class="note">Честно о качестве. 100% совпадения на демо-новостях получены на тех же текстах, '
                'по которым настраивались правила, поэтому это не доказательство точности на реальных новостях. '
                'Прогноз на демо-данных пока не лучше простого правила «завтра = сегодня», поэтому он помечен как '
                'примерный.</div>', unsafe_allow_html=True)

    st.markdown(section("Источники данных"), unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([{"Источник": s.name, "Тип": SOURCE_TYPE.get(s.source_type, s.source_type),
                                "Надёжность": s.reliability, "Состояние": ACCESS.get(s.access_status, s.access_status),
                                "Адрес": s.url} for s in SOURCES]),
                 hide_index=True, width="stretch", column_config={"Адрес": st.column_config.LinkColumn("Адрес")})
    notes = json.loads(data.run.get("notes") or "{}")
    if notes:
        st.markdown(section("Последний сбор данных"), unsafe_allow_html=True)
        rep = pd.DataFrame(notes.get("news", []) + notes.get("indicators", []))
        rep["status"] = rep["status"].map({"ok": "получено", "demo": "демо", "fallback": "взяты демо-данные",
                                           "unavailable": "недоступно"}).fillna(rep["status"])
        rep = rep.rename(columns={"source": "Источник", "status": "Результат", "items": "Записей", "error": "Ошибка"})
        st.dataframe(rep, hide_index=True, width="stretch")
    with st.expander("Параметры расчёта (сохраняются, чтобы результат можно было повторить)"):
        st.caption(f"Расчёт {data.run['run_id']} · версия модели {data.run['model_version']} · режим {data.run['data_mode']}")
        st.json(json.loads(data.run["parameters"]), expanded=False)
