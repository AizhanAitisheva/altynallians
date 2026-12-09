"""Smart Digest: executive and department-specific analytical reports.

Structure of every topic: EVENT → BUSINESS IMPACT → AFFECTED DEPARTMENTS →
RECOMMENDED ACTION. At most seven topics, ranked by
    priority = |I_i| × R_i × T_i   (impact, reliability, recency)
using the lead report of each event cluster, so duplicates never take two
slots. All numbers come from the analytical snapshot.
"""
from __future__ import annotations

import html
import io
import json
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

import config
from analytics.impact_index import interpret
from analytics.reliability import STATUS_LABELS
from analytics.snapshot import RunData, Snapshot
from database.db import insert_many, session
from digest.recommendations import assess
from analytics.feedback import SCALE
from digest.summarizer import first_sentences, fmt_change, fmt_index

MAX_TOPICS = 7


def _dept_names(ids) -> list[str]:
    return [config.DEPARTMENTS[i]["name"] for i in ids if i in config.DEPARTMENTS]


def select_topics(snap: Snapshot, dept_impacts: pd.DataFrame, department: str | None = None,
                  limit: int = MAX_TOPICS) -> list[dict]:
    ev = snap.active.copy()
    if ev.empty:
        return []
    ev = ev[(ev["impact"] != 0) | (ev["magnitude"] >= 1.0)]
    if department:
        ids = dept_impacts[dept_impacts["department_id"] == department].set_index("event_id")["coefficient"]
        ev = ev[ev["event_id"].isin(ids.index)]
        ev["m"] = ev["event_id"].map(ids)
    else:
        ev["m"] = 1.0
    ev["priority"] = (ev["impact"].abs() + 0.25 * ev["magnitude"]) * ev["reliability"] * ev["temporal_decay"] * ev["m"]
    lead = ev.sort_values("priority", ascending=False).drop_duplicates(["cluster_id", "direction"])
    topics = []
    for _, e in lead.head(limit).iterrows():
        a = assess(e)
        deps = dept_impacts[dept_impacts["event_id"] == e["event_id"]].sort_values("coefficient", ascending=False)
        related = snap.active[(snap.active["cluster_id"] == e["cluster_id"])]
        topics.append({
            "event_id": e["event_id"], "news_id": e["event_id"].split(":")[-1], "title": e["title"], "summary": first_sentences(e["text"], 2),
            "date": e["published_at"].date().isoformat(), "source": e["source_name"], "url": e["url"],
            "impact": float(e["impact"]), "magnitude": float(e["magnitude"]), "direction": int(e["direction"]),
            "contribution": float(e["contribution"]), "reliability": float(e["reliability"]),
            "reliability_status": e["reliability_status"], "business_impact": a["business_impact"],
            "action": a["action"], "caveat": a["caveat"],
            "departments": _dept_names(deps["department_id"].head(5)),
            "n_reports": int(len(related)), "data_status": e["data_status"],
        })
    return topics


def _drivers(snap: Snapshot, sign: int, n: int = 3, event_ids=None) -> list[str]:
    ev = snap.active if event_ids is None else snap.active[snap.active["event_id"].isin(event_ids)]
    ev = ev[ev["direction"] == sign].sort_values("contribution", ascending=sign < 0)
    ev = ev.drop_duplicates("cluster_id")
    return [t for t in ev["title"].head(n)]


def build_digest(snap: Snapshot, data: RunData, department: str | None = None) -> dict:
    value = snap.combined.value
    status, _ = interpret(value)
    dept_row = None
    if department:
        dept_row = snap.departments.set_index("department_id").loc[department]
        prev_row = snap.departments_prev.set_index("department_id").loc[department]
        value = None if pd.isna(dept_row["index_value"]) else float(dept_row["index_value"])
        prev = None if pd.isna(prev_row["index_value"]) else float(prev_row["index_value"])
        status, _ = interpret(value)
    else:
        prev = snap.previous_value
    topics = select_topics(snap, data.dept_impacts, department)
    ind = snap.indicators.dropna(subset=["impact_score"]).copy()
    if department:
        ind = ind[ind["indicator_id"].map(lambda k: config.INDICATORS[k]["departments"].get(department, 0) > 0)]
    ind = ind.reindex(ind["impact_score"].abs().sort_values(ascending=False).index)

    dep_ids = set(data.dept_impacts[data.dept_impacts["department_id"] == department]["event_id"]) \
        if department else None
    neg, pos = _drivers(snap, -1, event_ids=dep_ids), _drivers(snap, 1, event_ids=dep_ids)
    n_ev = len(snap.active) if not department else int(snap.active["event_id"].isin(dep_ids).sum())
    affected = (data.dept_impacts[data.dept_impacts["event_id"].isin(snap.active["event_id"])]
                .merge(snap.active[["event_id", "effective_weight"]], on="event_id")
                .assign(w=lambda d: d["coefficient"] * d["effective_weight"])
                .groupby("department_id")["w"].sum().sort_values(ascending=False))
    top_depts = _dept_names(affected.head(4).index)
    ind_txt = "; ".join(f"{r['name'].lower()} — {'помогает' if r['impact_score'] > 0 else 'мешает'}"
                        for _, r in ind.head(3).iterrows())
    who = config.DEPARTMENTS[department]["name"] if department else "Альянс Алтын"
    demo = (snap.active["data_status"] == "demo").any() or (snap.indicators["data_status"] == "demo").any()
    from utils.labels import reliability_word, ru_date

    rel_w = snap.reliability.get("weighted_reliability") if snap.reliability else None
    summary = (
        f"На {ru_date(snap.as_of, long=True)} внешняя обстановка для подразделения «{who}» — "
        f"{status.lower()} (индекс {fmt_index(value)} по шкале от −5 до +5; {fmt_change(value, prev)}). "
        f"Учтено новостей: {n_ev}{', внешних показателей: ' + str(len(ind)) if len(ind) else ''}; "
        f"достоверность данных {reliability_word(rel_w)}. "
        + (f"Что ухудшает обстановку: {'; '.join(neg)}. " if neg else "")
        + (f"Что улучшает: {'; '.join(pos)}. " if pos else "")
        + (f"Показатели: {ind_txt}. " if ind_txt else "")
        + (f"Больше всего затронуты: {', '.join(top_depts)}." if top_depts and not department else "")
    )
    if not department:
        summary = summary.replace("для подразделения «Альянс Алтын»", "для компании «Альянс Алтын»")
    actions = []
    for t in topics:
        if t["action"] not in actions:
            actions.append(t["action"])
    digest = {
        "digest_id": f"DG-{uuid.uuid4().hex[:10]}", "created_at": datetime.now().isoformat(timespec="seconds"),
        "audience": department or "executive", "audience_name": who,
        "period_start": snap.start.date().isoformat(), "period_end": snap.as_of.date().isoformat(),
        "index_value": value, "previous_value": prev, "status": status, "summary": summary, "topics": topics,
        "positive": [t for t in topics if t["direction"] > 0], "negative": [t for t in topics if t["direction"] < 0],
        "affected_departments": top_depts if not department else [who],
        "actions": actions[:MAX_TOPICS],
        "indicators": [{"name": r["name"], "value": r["value"], "unit": r["unit"], "z": r["z_score"],
                        "impact": r["impact_score"], "status": r["data_status"]} for _, r in ind.iterrows()],
        "critical": [t for t in topics if t["impact"] <= config.CRITICAL_NEGATIVE_THRESHOLD
                     or t["impact"] >= config.SIGNIFICANT_POSITIVE_THRESHOLD],
        "attention": [t for t in topics if abs(t["impact"]) >= config.ATTENTION_THRESHOLD],
        "dashboard_url": config.DASHBOARD_URL, "contains_demo_data": bool(demo),
        "n_events": n_ev,
    }
    return digest


# ------------------------------------------------------------------ rendering
def render_html(d: dict) -> str:
    e = html.escape
    c = config.COLORS

    def color(v):
        return c["negative"] if v is not None and v < -0.5 else c["positive"] if v is not None and v > 0.5 else c["muted"]

    topics_html = ""
    from utils.labels import ru_date

    def rate_links(t):
        base = d["dashboard_url"].rstrip("/")
        aud = d["audience"]
        return " ".join(
            f'<a class="rate" title="{k} — {SCALE[k]}" href="{base}/?rate={e(t["news_id"])}&amp;dept={e(aud)}&amp;score={k}">{k}</a>'
            for k in range(6)) + '<div class="meta">0 — не касается · 3 — требует внимания · 5 — может остановить работу</div>'

    for i, t in enumerate(d["topics"], 1):
        arrow = "▲" if t["direction"] > 0 else "▼" if t["direction"] < 0 else "●"
        caveat = f'<div class="caveat">⚠ {e(t["caveat"])}</div>' if t["caveat"] else ""
        topics_html += f"""
        <div class="topic">
          <div class="th"><span class="num">{i}</span><span class="tt">{e(t['title'])}</span>
            <span class="imp" style="color:{color(t['impact'])}">{arrow} {fmt_index(t['impact'])}</span></div>
          <table class="tb">
            <tr><td>Что произошло</td><td>{e(t['summary'])}<div class="meta">{e(t['source'])} · {ru_date(t['date'])} ·
               <a href="{e(t['url'])}">ссылка на источник</a> · {e(STATUS_LABELS.get(t['reliability_status'], ''))}
               {' · сообщений об этом: ' + str(t['n_reports']) if t['n_reports'] > 1 else ''}</div></td></tr>
            <tr><td>Чем важно</td><td>{e(t['business_impact'])}</td></tr>
            <tr><td>Кого касается</td><td>{e(', '.join(t['departments']))}</td></tr>
            <tr><td>Что сделать</td><td>{e(t['action'])}{caveat}</td></tr>
            <tr><td>Насколько полезно?</td><td>{rate_links(t)}</td></tr>
          </table>
        </div>"""
    from utils.labels import DATA_STATUS, ru_date, ru_num

    ind_html = "".join(
        f"<tr><td>{e(i['name'])}</td><td>{ru_num(i['value'], 2, False)} {e(i['unit'])}</td>"
        f"<td style='color:{color(i['impact'])}'>{'помогает' if i['impact'] > 0.25 else 'мешает' if i['impact'] < -0.25 else 'нейтрально'} "
        f"({ru_num(i['impact'])})</td><td>{e(DATA_STATUS.get(i['status'], i['status']))}</td></tr>"
        for i in d["indicators"])
    demo_banner = ('<div class="demo">ДЕМО-ДАННЫЕ — дайджест построен на учебных (вымышленных) данных '
                   'и не описывает реальные события.</div>') if d["contains_demo_data"] else ""
    idx = fmt_index(d["index_value"])
    return f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<title>Дайджест — {e(d['audience_name'])} — {ru_date(d['period_end'])}</title>
<style>
body{{font-family:Inter,Segoe UI,Arial,sans-serif;background:{c['bg']};color:{c['text']};margin:0}}
.wrap{{max-width:860px;margin:0 auto;background:#fff}}
.hd{{background:{c['charcoal']};color:#fff;padding:22px 28px;border-bottom:4px solid {c['orange']}}}
.hd h1{{margin:0;font-size:20px;font-weight:600}} .hd .sub{{color:#bbb;font-size:13px;margin-top:4px}}
.kpi{{display:flex;gap:28px;padding:20px 28px;border-bottom:1px solid {c['grid']}}}
.kpi .v{{font-size:34px;font-weight:700}} .kpi .l{{font-size:12px;color:{c['muted']};text-transform:uppercase;letter-spacing:.04em}}
.sec{{padding:18px 28px}} h2{{font-size:15px;margin:0 0 10px;color:{c['charcoal']};text-transform:uppercase;letter-spacing:.05em;border-left:3px solid {c['orange']};padding-left:8px}}
.topic{{border:1px solid {c['grid']};margin-bottom:12px}} .th{{display:flex;gap:10px;align-items:center;padding:10px 12px;background:#fafaf8}}
.num{{background:{c['charcoal']};color:#fff;font-size:12px;padding:2px 7px}} .tt{{flex:1;font-weight:600;font-size:14px}} .imp{{font-weight:700}}
.tb{{width:100%;border-collapse:collapse;font-size:13px}} .tb td{{padding:7px 12px;border-top:1px solid {c['grid']};vertical-align:top}}
.tb td:first-child{{width:150px;color:{c['muted']};font-size:12px;text-transform:uppercase}}
.meta{{color:{c['muted']};font-size:12px;margin-top:4px}} .caveat{{color:#8a5a00;font-size:12px;margin-top:4px}}
.demo{{background:#fff4e5;color:#8a5a00;padding:8px 28px;font-size:12px;font-weight:600}}
table.ind{{width:100%;border-collapse:collapse;font-size:13px}} table.ind td,table.ind th{{padding:6px 8px;border-bottom:1px solid {c['grid']};text-align:left}}
ul{{margin:0;padding-left:18px;font-size:13px}} li{{margin-bottom:4px}} a{{color:{c['orange']}}}
a.rate{{display:inline-block;min-width:26px;text-align:center;border:1px solid {c['grid']};border-radius:8px;padding:3px 0;margin-right:4px;text-decoration:none;color:{c['text']};font-weight:600}}
a.rate:hover{{background:{c['orange']};color:#fff}}
.ft{{padding:16px 28px;font-size:11px;color:{c['muted']};border-top:1px solid {c['grid']}}}
</style></head><body><div class="wrap">
<div class="hd"><h1>Альянс Алтын · Дайджест внешней обстановки</h1>
<div class="sub">{e(d['audience_name'])} · период {ru_date(d['period_start'])} – {ru_date(d['period_end'])} · сформирован {ru_date(d['created_at'])}</div></div>
{demo_banner}
<div class="kpi"><div><div class="l">Индекс (от −5 до +5)</div><div class="v" style="color:{color(d['index_value'])}">{idx}</div></div>
<div><div class="l">Обстановка</div><div style="font-size:16px;font-weight:600;margin-top:8px">{e(d['status'])}</div>
<div class="meta">{e(fmt_change(d['index_value'], d['previous_value']))}</div></div>
<div><div class="l">Учтено новостей</div><div style="font-size:16px;font-weight:600;margin-top:8px">{d['n_events']}</div></div></div>
<div class="sec"><h2>Кратко</h2><p style="font-size:14px;line-height:1.55">{e(d['summary'])}</p></div>
<div class="sec"><h2>Главные темы (до 7)</h2>{topics_html or '<p>За выбранный период важных событий нет.</p>'}</div>
<div class="sec"><h2>Что рекомендуется сделать</h2><ul>{''.join(f'<li>{e(a)}</li>' for a in d['actions'])}</ul>
<p class="meta">Система только помогает анализировать. Решения принимают ответственные специалисты.</p></div>
{'<div class="sec"><h2>Внешние показатели</h2><table class="ind"><tr><th>Показатель</th><th>Значение</th><th>Влияние</th><th>Данные</th></tr>' + ind_html + '</table></div>' if ind_html else ''}
<div class="ft">Подробности в дашборде: <a href="{e(d['dashboard_url'])}">{e(d['dashboard_url'])}</a>.
Индекс — средневзвешенная оценка новостей и внешних показателей по шкале от −5 (очень плохо) до +5 (очень хорошо).</div>
</div></body></html>"""


def render_pdf(d: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    from utils.labels import ru_date

    font = "Helvetica"
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
                 "C:/Windows/Fonts/segoeui.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        try:
            pdfmetrics.registerFont(TTFont("UniSans", path))
            font = "UniSans"
            break
        except Exception:
            continue
    ss = getSampleStyleSheet()
    body = ParagraphStyle("b", parent=ss["BodyText"], fontName=font, fontSize=9, leading=12)
    h = ParagraphStyle("h", parent=body, fontSize=11, leading=14, spaceBefore=8, spaceAfter=4,
                       textColor=colors.HexColor(config.COLORS["charcoal"]))
    title = ParagraphStyle("t", parent=body, fontSize=15, leading=19)
    e = html.escape
    story = [Paragraph("Альянс Алтын · Дайджест внешней обстановки", title),
             Paragraph(f"{e(d['audience_name'])} · {ru_date(d['period_start'])} – {ru_date(d['period_end'])}", body)]
    if d["contains_demo_data"]:
        story.append(Paragraph("<b>ДЕМО-ДАННЫЕ — построено на учебных (вымышленных) данных.</b>", body))
    story += [Spacer(1, 4 * mm),
              Paragraph(f"<b>Индекс: {fmt_index(d['index_value'])}</b> — {e(d['status'])} "
                        f"({e(fmt_change(d['index_value'], d['previous_value']))})", body),
              Paragraph("Кратко", h), Paragraph(e(d["summary"]), body), Paragraph("Главные темы", h)]
    for i, t in enumerate(d["topics"], 1):
        rows = [[Paragraph("Что произошло", body), Paragraph(f"{e(t['summary'])}<br/><font color='#6B6B6B'>{e(t['source'])} · "
                                                     f"{ru_date(t['date'])} · {e(STATUS_LABELS.get(t['reliability_status'], ''))} · {e(t['url'])}</font>", body)],
                [Paragraph("Чем важно", body), Paragraph(e(t["business_impact"]), body)],
                [Paragraph("Кого касается", body), Paragraph(e(", ".join(t["departments"])), body)],
                [Paragraph("Что сделать", body), Paragraph(e(t["action"]) + (f"<br/><i>{e(t['caveat'])}</i>" if t["caveat"] else ""), body)]]
        story.append(Paragraph(f"<b>{i}. {e(t['title'])}</b> (оценка {fmt_index(t['impact'])})", body))
        tbl = Table(rows, colWidths=[28 * mm, 142 * mm])
        tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#DDDDDD")),
                                 ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        story += [tbl, Spacer(1, 3 * mm)]
    story.append(Paragraph("Что рекомендуется сделать", h))
    for a in d["actions"]:
        story.append(Paragraph("• " + e(a), body))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(f"Подробности в дашборде: {e(d['dashboard_url'])}. Решения принимают ответственные специалисты.", body))
    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=16 * mm, title="Дайджест внешней обстановки").build(story)
    return buf.getvalue()


def save_digest(d: dict, run_id: str, html_text: str, db_path=None) -> None:
    with session(db_path) as conn:
        insert_many(conn, "digest_reports", [{
            "digest_id": d["digest_id"], "run_id": run_id, "created_at": d["created_at"],
            "audience": d["audience"], "period_start": d["period_start"], "period_end": d["period_end"],
            "index_value": d["index_value"], "html": html_text,
            "payload": json.dumps(d, ensure_ascii=False, default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o)),
        }])
