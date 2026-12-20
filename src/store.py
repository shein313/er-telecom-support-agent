"""Session and message persistence.

Thin CRUD helpers over the ``sessions`` and ``messages`` tables. Everything here
is synchronous SQLite; the pipeline calls it under FastAPI's threadpool.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from . import db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def ensure_session(session_id: str) -> dict[str, Any]:
    """Return the session row, creating it on first contact."""
    conn = db.get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            now = _now()
            conn.execute(
                "INSERT INTO sessions (id, state, turns, created_at, updated_at) "
                "VALUES (?, 'open', 0, ?, ?)",
                (session_id, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return dict(row)
    finally:
        conn.close()


def get_session(session_id: str) -> dict[str, Any] | None:
    conn = db.get_conn()
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def increment_turn(session_id: str) -> int:
    """Bump the user-turn counter and return the new value."""
    conn = db.get_conn()
    try:
        conn.execute(
            "UPDATE sessions SET turns = turns + 1, updated_at = ? WHERE id = ?",
            (_now(), session_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT turns FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        return int(row["turns"]) if row else 0
    finally:
        conn.close()


def set_state(session_id: str, state: str) -> None:
    conn = db.get_conn()
    try:
        conn.execute(
            "UPDATE sessions SET state = ?, updated_at = ? WHERE id = ?",
            (state, _now(), session_id),
        )
        conn.commit()
    finally:
        conn.close()


def add_message(
    session_id: str,
    role: str,
    content: str,
    *,
    intent: str | None = None,
    sentiment: float | None = None,
    route: str | None = None,
    citations: list[dict[str, Any]] | None = None,
) -> int:
    conn = db.get_conn()
    try:
        cur = conn.execute(
            "INSERT INTO messages "
            "(session_id, role, content, intent, sentiment, route, citations, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                content,
                intent,
                sentiment,
                route,
                json.dumps(citations) if citations is not None else None,
                _now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def get_messages(session_id: str) -> list[dict[str, Any]]:
    conn = db.get_conn()
    try:
        rows = conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            if item.get("citations"):
                try:
                    item["citations"] = json.loads(item["citations"])
                except (TypeError, json.JSONDecodeError):
                    item["citations"] = []
            else:
                item["citations"] = []
            out.append(item)
        return out
    finally:
        conn.close()


def history_for_llm(session_id: str, limit: int = 6) -> list[dict[str, str]]:
    """Return the last ``limit`` user/assistant turns as chat messages."""
    messages = get_messages(session_id)
    trimmed = [m for m in messages if m["role"] in ("user", "assistant")][-limit:]
    return [{"role": m["role"], "content": m["content"]} for m in trimmed]
