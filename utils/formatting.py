"""Фирменный стиль «Альянс Алтын» (по брендбуку): CSS, шаблон графиков, HTML-компоненты."""
from __future__ import annotations

import html

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

import config

C = config.COLORS
FONT = "Onest, 'Segoe UI', Roboto, Arial, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@300;400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select, [class*="st-"] {{ font-family: {FONT} !important; }}
.material-symbols-rounded, [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
.stApp {{ background: {C['bg']}; }}
header[data-testid="stHeader"] {{ background: transparent; height: 2.4rem; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1480px; }}

/* боковая панель */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid {C['grid']}; }}
section[data-testid="stSidebar"] .stRadio label p {{ font-size: 15px; }}
section[data-testid="stSidebar"] .nav-h {{ font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    color: {C['light_grey']}; margin: 14px 0 4px; display: flex; align-items: center; gap: 8px; }}
section[data-testid="stSidebar"] .nav-h:after {{ content: ""; flex: 1; border-top: 1px solid {C['grid']}; }}
section[data-testid="stSidebar"] .stButton button {{ background: {C['orange']}; color: #fff; border: 0; border-radius: 12px;
    width: 100%; font-weight: 600; }}

/* шапка страницы в стиле брендбука */
.aa-rule {{ display: flex; align-items: center; gap: 10px; font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
    color: {C['charcoal']}; margin-bottom: 14px; }}
.aa-rule .ln {{ flex: 1; border-top: 1px solid {C['charcoal']}; opacity: .5; }}
.aa-rule .pl {{ font-size: 18px; font-weight: 300; line-height: 1; color: {C['orange']}; }}
.aa-title {{ display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; margin-bottom: 18px; }}
.aa-title .num {{ color: {C['orange']}; font-size: 20px; margin-right: 12px; font-weight: 400; }}
.aa-title h1 {{ font-size: 38px; font-weight: 300; margin: 0; padding: 0; line-height: 1.1; color: {C['black']}; }}
.aa-title .q {{ font-size: 16px; color: {C['charcoal_2']}; margin-top: 6px; }}
.aa-title .meta {{ text-align: right; font-size: 12px; color: {C['charcoal_2']}; white-space: nowrap; }}

.aa-badge {{ display: inline-block; font-size: 11px; font-weight: 600; padding: 3px 9px; border-radius: 20px;
    letter-spacing: .03em; }}
.b-demo {{ background: #FFF1DC; color: #9A4A00; border: 1px solid #FFD29A; }}
.b-live {{ background: #E6F4F3; color: #00665F; border: 1px solid #A6DAD6; }}
.b-historical {{ background: #F0F0EE; color: #555; border: 1px solid #DDD; }}
.b-missing {{ background: #FDE7E1; color: #A42000; border: 1px solid #F5B6A5; }}
.b-neg {{ background: #FDE7E1; color: #A42000; }} .b-pos {{ background: #E4EDF9; color: #234F8F; }}
.b-neu {{ background: #EFEFED; color: #555; }}

/* карточки */
.kpi {{ background: {C['card']}; border: 1px solid {C['grid']}; border-radius: 20px; padding: 16px 18px 14px;
    height: 100%; min-height: 128px; position: relative; }}
.kpi .l {{ font-size: 12px; color: {C['charcoal_2']}; font-weight: 500; padding-right: 22px; }}
.kpi .v.w {{ font-size: 26px; }}
.kpi .v {{ font-size: 34px; font-weight: 500; line-height: 1.15; margin-top: 6px; color: {C['text']}; }}
.kpi .d {{ font-size: 12.5px; color: {C['charcoal_2']}; margin-top: 4px; }}
.kpi .i {{ position: absolute; top: 12px; right: 14px; width: 18px; height: 18px; border-radius: 50%;
    border: 1px solid {C['light_grey']}; color: {C['charcoal_2']}; font-size: 11px; text-align: center;
    line-height: 16px; cursor: help; }}
.kpi.hero {{ border: 0; color: #fff; }}
.kpi.hero .l, .kpi.hero .d, .kpi.hero .v {{ color: #fff; }}
.kpi.hero .v {{ font-size: 46px; }}
.kpi.hero .i {{ border-color: rgba(255,255,255,.7); color: #fff; }}
.kpi.mini {{ min-height: 104px; padding: 12px 14px; }}
.kpi.mini .v {{ font-size: 26px; }}
.sec {{ display: flex; align-items: center; gap: 10px; margin: 22px 0 10px; }}
.sec .t {{ font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: {C['black']}; }}
.sec .ln {{ flex: 1; border-top: 1px solid {C['grid']}; }}
.sec .pl {{ color: {C['orange']}; font-size: 18px; font-weight: 300; }}
.panel {{ background: {C['card']}; border: 1px solid {C['grid']}; border-radius: 20px; padding: 14px 16px; }}
.lead {{ background: linear-gradient(110deg, #FFF8EC 0%, #FFFFFF 55%); border: 1px solid #FBE0B5; border-radius: 24px;
    padding: 18px 24px; margin-bottom: 16px; font-size: 16px; line-height: 1.55; color: {C['text']}; }}
.lead .big {{ font-size: 22px; font-weight: 500; }}
.lead ul {{ margin: 6px 0 0 0; padding-left: 20px; font-size: 15px; }}
.hint {{ background: #FFFFFF; border: 1px dashed #D7D7D3; border-radius: 14px; padding: 10px 14px; font-size: 13.5px;
    color: #444; margin: 4px 0 12px; }}
.note {{ font-size: 12.5px; color: {C['charcoal_2']}; }}
.warnbox {{ background: #FFF6E8; border: 1px solid #FFD29A; border-radius: 14px; color: #7A3E00; padding: 9px 14px;
    font-size: 13.5px; margin: 6px 0 10px; }}
.ncard {{ background: {C['card']}; border: 1px solid {C['grid']}; border-left: 5px solid {C['neutral']};
    border-radius: 16px; padding: 12px 16px; margin-bottom: 4px; }}
.ncard.neg {{ border-left-color: {C['negative']}; }} .ncard.pos {{ border-left-color: {C['positive']}; }}
.ncard.hi {{ box-shadow: 0 0 0 2px {C['yellow']} inset; }}
.ncard .h {{ font-weight: 600; font-size: 15.5px; color: {C['text']}; }}
.ncard .m {{ font-size: 12.5px; color: {C['charcoal_2']}; margin: 3px 0 6px; }}
.ncard .x {{ font-size: 13.5px; color: #333; margin-top: 6px; }}
.rs {{ display: inline-block; font-size: 12px; margin-right: 10px; color: #444; }}
.rs b {{ display: inline-block; min-width: 18px; text-align: center; color: #fff; border-radius: 6px; margin-left: 4px; }}
.zone {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }}
div[data-testid="stExpander"] {{ background: {C['card']}; border-radius: 16px; border: 1px solid {C['grid']}; }}
div[data-testid="stExpander"] details {{ border: 0; }}
div[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 500; }}
</style>
"""


def register_template() -> None:
    t = go.layout.Template()
    t.layout = go.Layout(
        font=dict(family=FONT, size=12.5, color=C["text"]),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        colorway=list(config.CATEGORY_COLORS.values()),
        xaxis=dict(gridcolor=C["grid"], linecolor="#D5D5D2", zerolinecolor="#D5D5D2", ticks="outside",
                   tickcolor="#D5D5D2"),
        yaxis=dict(gridcolor=C["grid"], linecolor="#D5D5D2", zerolinecolor="#9E9E99", zerolinewidth=1),
        margin=dict(l=48, r=18, t=36, b=40),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#D5D5D2", font=dict(family=FONT, color=C["text"])),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=13, color=C["black"]), x=0, xanchor="left"),
        separators=", ",
    )
    pio.templates["altyn"] = t
    pio.templates.default = "altyn"


# ------------------------------------------------------------- смысловые цвета
def zone_color(v) -> str:
    """Красный — угроза, серый — нейтрально, синий — возможность (по ТЗ)."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return C["neutral"]
    return C["negative"] if v < -0.5 else C["positive"] if v > 0.5 else C["charcoal_2"]


value_color = zone_color


def diverging_color(v) -> str:
    if v is None or not np.isfinite(v):
        return C["neutral"]
    return C["negative"] if v < 0 else C["positive"] if v > 0 else C["neutral"]


def fmt(v, digits: int = 2, sign: bool = True) -> str:
    from utils.labels import ru_num

    return ru_num(v, digits, sign)


# ------------------------------------------------------------------ компоненты
def page_header(num: int, title: str, question: str, updated: str, is_demo: bool) -> str:
    badge_html = badge("ДЕМО-ДАННЫЕ — вымышленные, для показа", "demo") if is_demo else badge("Реальные данные", "live")
    return (f'<div class="aa-rule"><span class="pl">+</span>Раздел {num:02d}<span class="ln"></span>'
            f'<span>ALLIANCE-ALTYN.KG</span><span class="pl">+</span><span class="ln"></span>'
            f'<span>Внешняя обстановка</span><span class="pl">+</span></div>'
            f'<div class="aa-title"><div><div style="display:flex;align-items:baseline"><span class="num">{num:02d}</span>'
            f'<h1>{html.escape(title)}</h1></div><div class="q">{html.escape(question)}</div></div>'
            f'<div class="meta">Обновлено: <b>{html.escape(updated)}</b><br><br>{badge_html}</div></div>')


def kpi(label: str, value: str, detail: str = "", color: str | None = None, hero: bool = False,
        help: str = "", mini: bool = False, bg: str | None = None) -> str:
    style = f' style="color:{color}"' if color and not hero else ""
    cls = "kpi" + (" hero" if hero else "") + (" mini" if mini else "")
    bg_style = f' style="background:{bg}"' if bg else ""
    info = f'<span class="i" title="{html.escape(help)}">i</span>' if help else ""
    word = value and not (value[0].isdigit() or value[0] in "−-+—")
    return (f'<div class="{cls}"{bg_style}>{info}<div class="l">{html.escape(label)}</div>'
            f'<div class="v{" w" if word else ""}"{style}>{value}</div><div class="d">{detail}</div></div>')


def hero_bg(v) -> str:
    col = zone_color(v)
    return f"linear-gradient(135deg, {col} 0%, {col}DD 100%)"


def badge(text: str, kind: str) -> str:
    return f'<span class="aa-badge b-{kind}">{html.escape(text)}</span>'


def status_badge(status: str) -> str:
    return badge({"demo": "Демо-данные", "live": "Онлайн", "historical": "Архив", "missing": "Нет данных"}
                 .get(status, status), status if status in ("demo", "live", "historical", "missing") else "historical")


def direction_badge(direction: int, threat_words: bool = False) -> str:
    if threat_words:
        return {1: badge("Возможность", "pos"), -1: badge("Угроза", "neg")}.get(int(direction), badge("Нейтрально", "neu"))
    return {1: badge("▲ Хорошо для компании", "pos"), -1: badge("▼ Плохо для компании", "neg")}.get(
        int(direction), badge("● Нейтрально", "neu"))


def section(title: str) -> str:
    return (f'<div class="sec"><span class="pl">+</span><span class="t">{html.escape(title)}</span>'
            f'<span class="ln"></span><span class="pl">+</span></div>')


def hint(text: str) -> str:
    return f'<div class="hint">{text}</div>'


def risk_chips(row) -> str:
    out = ""
    for c in config.CATEGORIES:
        v = row.get(f"risk_{c}", 0) or 0
        bg = config.CATEGORY_COLORS[c] if v > 0 else "#CFCFCB"
        out += f'<span class="rs">{config.CATEGORY_LABELS[c].split()[0]}<b style="background:{bg}">{int(v)}</b></span>'
    return out


def zone_dot(v) -> str:
    return f'<span class="zone" style="background:{zone_color(v)}"></span>'
