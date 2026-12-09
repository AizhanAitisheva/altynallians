"""Настройки: веса и пороги без программиста (сохраняются в settings.toml)."""
from __future__ import annotations

import streamlit as st

import config
from utils.components import section_help
from utils.formatting import hint
from utils.helpers import PageContext, refresh

LABELS = {"economic": "Экономика", "political": "Политика и право", "social": "Социум",
          "technological": "Технологии", "natural": "Природа"}
RU = {"economic": "экономика", "political": "политика", "social": "социум", "technological": "технологии",
      "natural": "природа"}


def _toml(w, t, hl, fc, sched, pilot, soc, nat) -> str:
    q = lambda x: f'"{x}"'
    lines = ["# Настройки системы «Альянс Алтын · Внешняя обстановка».",
             "# Сохранено со страницы «Настройки». Можно править и вручную.", "",
             '["веса_направлений"]'] + [f'{q(RU[c])} = {w[c]:.3f}' for c in config.CATEGORIES]
    lines += ["", '["пороги"]', f'"критично_негатив" = {t[0]}', f'"значимо_позитив" = {t[1]}',
              f'"важное_событие" = {t[2]}', f'"низкая_достоверность" = {t[3]}', "",
              '["устаревание_дней"]'] + [f'{q(k)} = {v}' for k, v in hl.items()]
    lines += ["", '["прогноз"]', f'"лямбда" = {fc[0]}', f'"горизонт_дней" = {fc[1]}', "",
              '["расписание"]', f'"сбор_данных" = "{sched[0]}"', f'"дайджест" = "{sched[1]}"',
              f'"проверка_срочных_минут" = {sched[2]}', "",
              '["пилотные_отделы"]', '"список" = [' + ", ".join(q(p) for p in pilot) + "]", "",
              '["социум"]', f'"окно_нормы_дней" = {soc[0]}', f'"ширина_коридора" = {soc[1]}', "",
              '["природа"]', f'"снег_см_в_день" = {nat[0]}', f'"осадки_мм_в_день" = {nat[1]}',
              f'"мороз_ниже_C" = {nat[2]}', f'"дорога_открыта_меньше_проц" = {nat[3]}', ""]
    return "\n".join(lines)


def render(ctx: PageContext) -> None:
    st.markdown(hint("Здесь можно поменять, как система считает индекс и когда присылает уведомления. Изменения "
                     "сохраняются в файл <b>settings.toml</b>, после чего данные пересчитываются. Программист не нужен."),
                unsafe_allow_html=True)
    with st.form("settings"):
        section_help("Вес каждого направления в индексе", "Насколько направление важно для общего индекса. "
                     "Сумма не обязана быть ровно 1 — система нормирует сама.")
        cols = st.columns(5)
        w = {c: col.slider(LABELS[c], 0.0, 1.0, float(config.CATEGORY_WEIGHTS[c]), 0.05)
             for col, c in zip(cols, config.CATEGORIES)}
        tot = sum(w.values()) or 1
        st.caption("После нормировки: " + " · ".join(f"{LABELS[c]} {w[c] / tot * 100:.0f}%" for c in config.CATEGORIES))

        section_help("Пороги уведомлений", "Срочное уведомление уходит, если оценка события ниже «критично» или "
                     "выше «значимо». «Важное событие» подсвечивается на дашборде.")
        c = st.columns(4)
        t = (c[0].number_input("Критично (минус)", -5.0, 0.0, float(config.CRITICAL_NEGATIVE_THRESHOLD), 0.5),
             c[1].number_input("Значимо (плюс)", 0.0, 5.0, float(config.SIGNIFICANT_POSITIVE_THRESHOLD), 0.5),
             c[2].number_input("Важное событие (по модулю)", 0.0, 5.0, float(config.ATTENTION_THRESHOLD), 0.25),
             c[3].number_input("Низкая достоверность ниже", 0.0, 1.0, float(config.LOW_RELIABILITY_WARNING), 0.05))

        section_help("Как быстро новость устаревает", "Через сколько дней влияние новости ослабевает вдвое.")
        keys = {"погода": "weather", "обычная": "ordinary", "рынок": "market", "общество": "social",
                "технологии": "technology", "законы": "regulatory"}
        c = st.columns(6)
        hl = {ru: col.number_input(ru.capitalize(), 0.5, 120.0, float(config.HALF_LIFE_DAYS[k]), 0.5)
              for col, (ru, k) in zip(c, keys.items())}

        section_help("Прогноз, расписание и рассылка", "Время — по Бишкеку.")
        c = st.columns(5)
        fc = (c[0].slider("Чувствительность прогноза", 0.1, 0.9, float(config.EWMA_LAMBDA), 0.05),
              c[1].number_input("Горизонт прогноза, дней", 1, 14, int(config.FORECAST_HORIZON)))
        sched = (c[2].text_input("Сбор данных", config.SCHEDULE["collect"]),
                 c[3].text_input("Дайджест", config.SCHEDULE["digest"]),
                 c[4].number_input("Проверка срочных, мин", 5, 240, int(config.SCHEDULE["alerts_every_min"])))
        pilot = st.multiselect("Отделы, получающие дайджест", config.DEPARTMENT_ORDER, config.PILOT_DEPARTMENTS,
                               format_func=lambda d: config.DEPARTMENTS[d]["name"])

        section_help("Социум и природа", "Коридор нормы для упоминаний и пороги потери рабочего дня.")
        c = st.columns(6)
        soc = (c[0].number_input("Окно нормы, дней", 7, 90, int(config.SOCIAL["baseline_days"])),
               c[1].number_input("Ширина коридора (σ)", 1.0, 4.0, float(config.SOCIAL["band_sigma"]), 0.5))
        nat = (c[2].number_input("Снег, см/день", 1.0, 100.0, float(config.NATURE["snow_cm"])),
               c[3].number_input("Осадки, мм/день", 1.0, 100.0, float(config.NATURE["precip_mm"])),
               c[4].number_input("Мороз ниже, °C", -50.0, 0.0, float(config.NATURE["frost_c"])),
               c[5].number_input("Дорога открыта < %", 0.0, 100.0, float(config.NATURE["road_open_pct"])))
        ok = st.form_submit_button("💾 Сохранить и пересчитать")
    if ok:
        config.SETTINGS_FILE.write_text(_toml(w, t, hl, fc, sched, pilot, soc, nat), encoding="utf-8")
        config.apply_settings()
        with st.spinner("Пересчитываем с новыми настройками…"):
            refresh()
        st.success("Настройки сохранены, индекс пересчитан.")
        st.rerun()
    with st.expander("Показать файл settings.toml"):
        st.code(config.SETTINGS_FILE.read_text(encoding="utf-8"), language="toml")
