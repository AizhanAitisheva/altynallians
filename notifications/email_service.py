"""Email notifications: executive digest, department digest and critical alerts.

Credentials come only from environment variables (see .env.example).
EMAIL_TEST_MODE=true (default) writes .eml previews to data/outbox instead of
sending; every attempt is logged in notification_logs.
"""
from __future__ import annotations

import smtplib
import ssl
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

import config
from database.db import insert_many, session


def classify_alert(impact: float) -> str:
    if impact <= config.CRITICAL_NEGATIVE_THRESHOLD:
        return "critical_negative"
    if impact >= config.SIGNIFICANT_POSITIVE_THRESHOLD:
        return "significant_positive"
    return "standard"


def build_message(subject: str, html_body: str, recipients: list[str], text_body: str = "") -> EmailMessage:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = config.SMTP["sender"]
    msg["To"] = ", ".join(recipients) if recipients else "preview@localhost"
    msg.set_content(text_body or "This message contains an HTML digest. Please use an HTML-capable mail client.")
    msg.add_alternative(html_body, subtype="html")
    return msg


def send(kind: str, subject: str, html_body: str, recipients: list[str], digest_id: str | None = None,
         test_mode: bool | None = None, db_path=None) -> dict:
    test = config.SMTP["test_mode"] if test_mode is None else test_mode
    msg = build_message(subject, html_body, recipients)
    status, detail = "preview", ""
    if test or not config.SMTP["host"] or not recipients:
        config.OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
        import uuid

        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in kind)
        path = Path(config.OUTBOX_DIR) / f"{datetime.now():%Y%m%d-%H%M%S}-{safe}-{uuid.uuid4().hex[:4]}.eml"
        path.write_bytes(bytes(msg))
        detail = f"test mode: preview written to {path.name}" if test else \
            "SMTP not configured or no recipients: preview only"
    else:
        try:
            with smtplib.SMTP(config.SMTP["host"], config.SMTP["port"], timeout=20) as s:
                if config.SMTP["use_tls"]:
                    s.starttls(context=ssl.create_default_context())
                if config.SMTP["user"]:
                    s.login(config.SMTP["user"], config.SMTP["password"])
                s.send_message(msg)
            status, detail = "sent", f"sent to {len(recipients)} recipient(s)"
        except Exception as exc:
            status, detail = "error", str(exc)[:300]
    with session(db_path) as conn:
        insert_many(conn, "notification_logs", [{
            "created_at": datetime.now().isoformat(timespec="seconds"), "kind": kind,
            "recipients": ", ".join(recipients), "subject": subject, "status": status, "detail": detail,
            "digest_id": digest_id}])
    return {"status": status, "detail": detail, "message": msg}


def alert_candidates(events) -> list[dict]:
    """Events crossing the configured critical thresholds."""
    out = []
    for _, e in events.iterrows():
        kind = classify_alert(float(e["impact"]))
        if kind != "standard":
            out.append({"kind": kind, "event_id": e["event_id"], "title": e["title"], "impact": float(e["impact"])})
    return out
