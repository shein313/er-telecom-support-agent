"""Escalation: tickets, priority scoring and the human-handoff webhook.

When the pipeline decides a conversation needs a person, it calls
:func:`escalate`, which:

1. Computes a priority from sentiment plus keyword signals.
2. Writes a ticket row (with the full transcript) to SQLite.
3. Fires the "notify a human" webhook to ``SUPPORT_WEBHOOK_URL`` if configured.

The webhook is best-effort: a failure or a missing URL never blocks the reply to
the customer; it is recorded on the ticket instead.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from . import config, db, store

# Words that push priority up regardless of sentiment.
_URGENT_KEYWORDS = {
    "urgent", "asap", "emergency", "immediately", "outage", "down", "cannot login",
    "can't login", "locked out", "data loss", "lost data", "deleted", "breach",
    "hacked", "unauthorized", "chargeback", "lawyer", "legal", "gdpr", "refund now",
    "production", "critical", "срочно", "немедленно", "искрит", "оголенные провода", "обрыв кабеля", "авария",
}
_HIGH_KEYWORDS = {
    "refund", "cancel", "cancellation", "billing", "charged", "overcharged",
    "double charged", "not working", "broken", "error", "bug", "sync failing",
    "возврат", "расторжение", "списание", "оплата", "не работает", "ошибка", "интернет пропал",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_priority(sentiment: float, intent: str, text: str) -> str:
    """Return one of low|medium|high|urgent.

    Starts from a base per intent, then raises for very negative sentiment or
    urgent keywords. Never silently lowers below the intent floor.
    """
    text_l = (text or "").lower()
    base = {
        "refund": 2,
        "angry": 3,
        "bug": 2,
        "tech_issue": 2,
        "tv_issue": 2,
        "billing": 2,
        "question": 1,
        "other": 1,
    }.get(intent, 1)

    score = base
    if sentiment <= -0.7:
        score += 2
    elif sentiment <= -0.4:
        score += 1

    if any(kw in text_l for kw in _URGENT_KEYWORDS):
        score += 2
    elif any(kw in text_l for kw in _HIGH_KEYWORDS):
        score += 1

    if score >= 5:
        return "urgent"
    if score >= 3:
        return "high"
    if score >= 2:
        return "medium"
    return "low"


def _next_ticket_id(conn) -> str:
    """Следующий номер заявки по максимальному существующему.

    ``COUNT(*) + 1`` ломался, если строки удалялись или два запроса приходили
    одновременно: номер мог совпасть с уже существующим. MAX по числовой части
    ``ERT-NNNNNN`` даёт монотонный номер, а PRIMARY KEY отсекает гонку.
    """
    row = conn.execute(
        "SELECT COALESCE(MAX(CAST(SUBSTR(id, 5) AS INTEGER)), 0) AS n "
        "FROM tickets WHERE id LIKE 'ERT-%'"
    ).fetchone()
    n = int(row["n"]) + 1
    return f"ERT-{n:06d}"


def _ticket_summary(row) -> dict[str, Any]:
    """Публичное представление заявки без тяжёлого transcript."""
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "subject": row["subject"],
        "intent": row["intent"],
        "sentiment": row["sentiment"],
        "priority": row["priority"],
        "state": row["state"],
        "reason": row["reason"],
        "webhook_status": row["webhook_status"],
        "created_at": row["created_at"],
    }


def _subject_from(transcript: list[dict[str, str]], intent: str) -> str:
    text=" ".join(m["content"] for m in transcript if m["role"]=="user").lower()
    if "los" in text: return "Нет интернета — индикатор LOS"
    if any(x in text for x in ("дважды", "двойн", "два раза", "повторн")) and any(x in text for x in ("спис", "оплат", "деньг")): return "Повторное списание средств"
    if any(x in text for x in ("искрит", "щиток", "оголен", "оголён")): return "Опасное повреждение проводов"
    if "приставк" in text or "телевизор" in text: return "Проблема с телевидением"
    if "скорост" in text: return "Низкая скорость интернета"
    if "wi-fi" in text or "wifi" in text: return "Проблема с Wi-Fi"
    if "интернет" in text: return "Проблема с интернетом"
    return {"refund":"Проверка начислений или возврат средств", "billing":"Вопрос по оплате", "tech_issue":"Техническая проблема", "tv_issue":"Проблема с телевидением"}.get(intent,"Обращение к специалисту")


def session_ticket(session_id):
    conn=db.get_conn()
    try:
        # rowid — истинный порядок вставки. Сортировка по created_at (точность
        # до секунды) и строковому id путала ERT-000010 и ERT-000009.
        row=conn.execute("SELECT id FROM tickets WHERE session_id=? ORDER BY rowid DESC LIMIT 1",(session_id,)).fetchone()
    finally: conn.close()
    return get_ticket(row["id"]) if row else None


def refresh_transcript(ticket_id, session_id):
    transcript=[{"role":m["role"],"content":m["content"]} for m in store.get_messages(session_id)]
    conn=db.get_conn()
    try:
        conn.execute("UPDATE tickets SET transcript=?, updated_at=? WHERE id=? AND session_id=?",(json.dumps(transcript,ensure_ascii=False),_now(),ticket_id,session_id))
        conn.commit()
    finally: conn.close()


def escalate(
    session_id: str,
    *,
    intent: str,
    sentiment: float,
    reason: str,
    latest_message: str,
) -> dict[str, Any]:
    """Create a ticket for a session and notify a human. Returns the ticket.

    Идемпотентно: если у сессии уже есть заявка, возвращается она, а новая не
    создаётся. Это защищает от дубликатов при повторном нажатии «Оформить»,
    повторной отправке запроса и гонке двух одновременных вызовов.
    """
    transcript = [
        {"role": m["role"], "content": m["content"]}
        for m in store.get_messages(session_id)
        if m["role"] in ("user", "assistant")
    ]
    priority = compute_priority(sentiment, intent, latest_message)
    subject = _subject_from(transcript, intent)
    now = _now()

    conn = db.get_conn()
    try:
        # BEGIN IMMEDIATE берёт блокировку записи до чтения MAX(id), поэтому
        # два параллельных escalate не получат один и тот же номер.
        if conn.in_transaction:
            conn.commit()
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT * FROM tickets WHERE session_id = ? ORDER BY rowid DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        if existing:
            conn.rollback()
            return _ticket_summary(existing)
        ticket_id = _next_ticket_id(conn)
        conn.execute(
            "INSERT INTO tickets "
            "(id, session_id, subject, intent, sentiment, priority, state, reason, "
            " transcript, webhook_status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?, ?)",
            (
                ticket_id,
                session_id,
                subject,
                intent,
                sentiment,
                priority,
                reason,
                json.dumps(transcript),
                "pending",
                now,
                now,
            ),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        # Гонка по PRIMARY KEY: заявку успел создать другой запрос.
        conn.rollback()
        existing = conn.execute(
            "SELECT * FROM tickets WHERE session_id = ? ORDER BY rowid DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        if existing:
            return _ticket_summary(existing)
        raise
    finally:
        conn.close()

    # Mark the session escalated and notify a human.
    store.set_state(session_id, "escalated")
    webhook_status = _notify_webhook(
        {
            "ticket_id": ticket_id,
            "session_id": session_id,
            "subject": subject,
            "intent": intent,
            "sentiment": sentiment,
            "priority": priority,
            "reason": reason,
            "created_at": now,
        }
    )
    _set_webhook_status(ticket_id, webhook_status)

    return {
        "id": ticket_id,
        "session_id": session_id,
        "subject": subject,
        "intent": intent,
        "sentiment": sentiment,
        "priority": priority,
        "state": "open",
        "reason": reason,
        "webhook_status": webhook_status,
        "created_at": now,
    }


def _notify_webhook(payload: dict[str, Any]) -> str:
    """POST the ticket summary to the configured webhook. Best-effort."""
    if not config.SUPPORT_WEBHOOK_URL:
        return "not_configured"
    try:
        import requests

        resp = requests.post(config.SUPPORT_WEBHOOK_URL, json=payload, timeout=5)
        if 200 <= resp.status_code < 300:
            return "sent"
        return f"error_{resp.status_code}"
    except Exception as exc:  # network, DNS, timeout, etc.
        return f"error_{type(exc).__name__}"


def _set_webhook_status(ticket_id: str, status: str) -> None:
    conn = db.get_conn()
    try:
        conn.execute(
            "UPDATE tickets SET webhook_status = ?, updated_at = ? WHERE id = ?",
            (status, _now(), ticket_id),
        )
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Read/update helpers used by the admin API
# --------------------------------------------------------------------------- #

_PRIORITY_ORDER = {"urgent": 0, "high": 1, "medium": 2, "low": 3}


def list_tickets(state: str | None = None) -> list[dict[str, Any]]:
    conn = db.get_conn()
    try:
        if state:
            rows = conn.execute(
                "SELECT id, session_id, subject, intent, sentiment, priority, state, "
                "reason, webhook_status, created_at, updated_at "
                "FROM tickets WHERE state = ?",
                (state,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, session_id, subject, intent, sentiment, priority, state, "
                "reason, webhook_status, created_at, updated_at FROM tickets"
            ).fetchall()
        tickets = [dict(r) for r in rows]
    finally:
        conn.close()
    tickets.sort(
        key=lambda t: (_PRIORITY_ORDER.get(t["priority"], 9), t["created_at"]),
    )
    return tickets


def get_ticket(ticket_id: str) -> dict[str, Any] | None:
    conn = db.get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM tickets WHERE id = ?", (ticket_id,)
        ).fetchone()
        if not row:
            return None
        ticket = dict(row)
    finally:
        conn.close()
    try:
        ticket["transcript"] = json.loads(ticket["transcript"])
    except (TypeError, json.JSONDecodeError):
        ticket["transcript"] = []
    return ticket


def update_ticket_state(ticket_id: str, state: str) -> bool:
    if state not in ("open", "in_progress", "resolved"):
        raise ValueError(f"invalid ticket state: {state}")
    conn = db.get_conn()
    try:
        cur = conn.execute(
            "UPDATE tickets SET state = ?, updated_at = ? WHERE id = ?",
            (state, _now(), ticket_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()
