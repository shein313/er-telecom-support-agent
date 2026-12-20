"""Проверка SQLite-хранилища, заявок и административного API.

Все тесты работают с временной базой: реальный ``data/support_agent.db`` не
открывается и не изменяется. Проверяются структура таблиц, уникальность
номеров заявок, идемпотентность создания, изоляция сессий, сохранение данных
после «перезапуска», изменение статуса, история диалога, миграция старой схемы
и коды ответов HTTP API.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src import config, db, escalation, store
from src import telecom_pipeline as p
from src.api import app


def _columns(conn, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}


def _indexes(conn, table: str) -> set[str]:
    return {row["name"] for row in conn.execute(f"PRAGMA index_list({table})")}


def test_schema() -> None:
    """Таблицы, обязательные колонки, первичный ключ и индексы."""
    conn = db.get_conn()
    try:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"sessions", "messages", "tickets"} <= tables, tables

        assert {"id", "state", "turns", "created_at", "updated_at"} <= _columns(conn, "sessions")
        assert {
            "id", "session_id", "role", "content", "intent", "sentiment",
            "route", "citations", "created_at",
        } <= _columns(conn, "messages")
        assert {
            "id", "session_id", "subject", "intent", "sentiment", "priority",
            "state", "reason", "transcript", "webhook_status", "created_at",
            "updated_at",
        } <= _columns(conn, "tickets")

        pk = [row for row in conn.execute("PRAGMA table_info(tickets)") if row["pk"]]
        assert pk and pk[0]["name"] == "id", pk

        assert "idx_messages_session" in _indexes(conn, "messages")
        assert "idx_tickets_session" in _indexes(conn, "tickets")
        assert "idx_tickets_state" in _indexes(conn, "tickets")
        assert "idx_tickets_created" in _indexes(conn, "tickets")
    finally:
        conn.close()


def test_ticket_ids_unique_and_sequential() -> None:
    """Номера заявок уникальны и монотонны даже при нескольких сессиях."""
    ids = []
    for index in range(5):
        sid = f"seq-{index}"
        store.ensure_session(sid)
        ticket = escalation.escalate(
            sid, intent="tech_issue", sentiment=0.0,
            reason="тест", latest_message="тест",
        )
        ids.append(ticket["id"])
    assert len(set(ids)) == len(ids), ids
    numbers = [int(ticket_id.split("-")[1]) for ticket_id in ids]
    assert numbers == sorted(numbers), numbers
    assert numbers == list(range(numbers[0], numbers[0] + len(numbers))), numbers


def test_escalate_is_idempotent() -> None:
    """Повторный escalate для той же сессии не создаёт дубликат."""
    sid = "idem"
    store.ensure_session(sid)
    first = escalation.escalate(
        sid, intent="billing", sentiment=0.0, reason="a", latest_message="a",
    )
    second = escalation.escalate(
        sid, intent="billing", sentiment=0.0, reason="b", latest_message="b",
    )
    assert first["id"] == second["id"]
    assert len([t for t in escalation.list_tickets() if t["session_id"] == sid]) == 1


def test_multiple_sessions_isolated() -> None:
    """Заявки из разных сессий не смешиваются."""
    for sid in ("multi-a", "multi-b", "multi-c"):
        store.ensure_session(sid)
        escalation.escalate(
            sid, intent="tech_issue", sentiment=0.0, reason=sid, latest_message=sid,
        )
    for sid in ("multi-a", "multi-b", "multi-c"):
        ticket = escalation.session_ticket(sid)
        assert ticket and ticket["session_id"] == sid
        assert ticket["reason"] == sid


def test_persistence_after_restart() -> None:
    """Данные остаются в файле после закрытия и повторного открытия соединений."""
    sid = "persist"
    store.ensure_session(sid)
    store.add_message(sid, "user", "не работает интернет")
    ticket = escalation.escalate(
        sid, intent="tech_issue", sentiment=-0.2,
        reason="нет сети", latest_message="не работает интернет",
    )
    # Эмуляция перезапуска: новое соединение читает тот же файл.
    conn = db.get_conn()
    try:
        row = conn.execute("SELECT * FROM tickets WHERE id=?", (ticket["id"],)).fetchone()
        assert row is not None
        assert row["session_id"] == sid
        count = conn.execute(
            "SELECT COUNT(*) AS n FROM messages WHERE session_id=?", (sid,)
        ).fetchone()["n"]
        assert count >= 1
    finally:
        conn.close()
    assert escalation.get_ticket(ticket["id"])["id"] == ticket["id"]
    assert store.get_session(sid)["id"] == sid


def test_update_state_and_history() -> None:
    """Статус меняется, история обращения сохраняется, ошибки валидируются."""
    sid = "state"
    store.ensure_session(sid)
    store.add_message(sid, "user", "проблема")
    ticket = escalation.escalate(
        sid, intent="tech_issue", sentiment=0.0, reason="r", latest_message="проблема",
    )
    assert escalation.update_ticket_state(ticket["id"], "in_progress") is True
    assert escalation.get_ticket(ticket["id"])["state"] == "in_progress"
    assert escalation.update_ticket_state("ERT-999999", "resolved") is False
    try:
        escalation.update_ticket_state(ticket["id"], "bad")
    except ValueError:
        pass
    else:
        raise AssertionError("ожидалось ValueError для недопустимого статуса")

    full = escalation.get_ticket(ticket["id"])
    assert isinstance(full["transcript"], list)
    assert any(m["content"] == "проблема" for m in full["transcript"])


def test_migration_adds_missing_columns() -> None:
    """Старая схема дополняется колонками без потери существующих строк."""
    original_path = config.DB_PATH
    try:
        config.DB_PATH = original_path.parent / "old_schema.db"
        conn = sqlite3.connect(str(config.DB_PATH))
        conn.execute("CREATE TABLE tickets (id TEXT PRIMARY KEY, session_id TEXT NOT NULL)")
        conn.execute("INSERT INTO tickets (id, session_id) VALUES ('ERT-000001', 's1')")
        conn.commit()
        conn.close()

        db.init_db()

        conn = db.get_conn()
        try:
            columns = _columns(conn, "tickets")
            assert {
                "subject", "priority", "state", "transcript",
                "webhook_status", "created_at", "updated_at",
            } <= columns, columns
            row = conn.execute("SELECT * FROM tickets WHERE id='ERT-000001'").fetchone()
            assert row["session_id"] == "s1"
            assert row["state"] == "open"
        finally:
            conn.close()
    finally:
        config.DB_PATH = original_path


def test_api_endpoints() -> None:
    """Все административные endpoints, коды HTTP и структура ответов."""
    sid = "api-session"
    store.ensure_session(sid)
    store.add_message(sid, "user", "не работает интернет")
    ticket = escalation.escalate(
        sid, intent="tech_issue", sentiment=-0.1,
        reason="нет сети", latest_message="не работает интернет",
    )

    with TestClient(app) as client:
        # health
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["database_ok"] is True

        # список заявок: категория, номер, дата, статус
        response = client.get("/admin/tickets")
        assert response.status_code == 200
        tickets = response.json()["tickets"]
        item = next(t for t in tickets if t["id"] == ticket["id"])
        assert item["intent"] == "tech_issue"
        assert item["created_at"]
        assert item["state"] == "open"

        # фильтр по статусу
        response = client.get("/admin/tickets", params={"state": "open"})
        assert response.status_code == 200
        assert all(t["state"] == "open" for t in response.json()["tickets"])
        # некорректный статус -> 422
        assert client.get("/admin/tickets", params={"state": "bad"}).status_code == 422

        # конкретная заявка с историей
        response = client.get(f"/admin/tickets/{ticket['id']}")
        assert response.status_code == 200
        assert response.json()["id"] == ticket["id"]
        assert isinstance(response.json()["transcript"], list)
        assert client.get("/admin/tickets/ERT-999999").status_code == 404

        # история диалога по сессии
        response = client.get(f"/admin/conversations/{sid}")
        assert response.status_code == 200
        assert response.json()["session"]["id"] == sid
        assert any(
            m["content"] == "не работает интернет"
            for m in response.json()["messages"]
        )
        assert client.get("/admin/conversations/missing").status_code == 404

        # изменение статуса
        response = client.patch(
            f"/admin/tickets/{ticket['id']}", json={"state": "resolved"}
        )
        assert response.status_code == 200
        assert response.json()["state"] == "resolved"
        assert escalation.get_ticket(ticket["id"])["state"] == "resolved"
        # невалидный статус -> 422
        assert client.patch(
            f"/admin/tickets/{ticket['id']}", json={"state": "bad"}
        ).status_code == 422
        # несуществующая заявка -> 404
        assert client.patch(
            "/admin/tickets/ERT-999999", json={"state": "open"}
        ).status_code == 404

        # история чата для виджета
        response = client.get(f"/chat/{sid}/history")
        assert response.status_code == 200
        assert response.json()["session_id"] == sid
        # некорректные запросы чата -> 422
        assert client.post(f"/chat/{sid}", json={"message": ""}).status_code == 422
        assert client.post(
            f"/chat/{sid}", json={"message": "x" * 5000}
        ).status_code == 422

        # статические страницы
        assert client.get("/admin-ui").status_code == 200
        assert "Панель заявок" in client.get("/admin-ui").text
        assert client.get("/widget.js").status_code == 200
        assert client.get("/").status_code == 200


def run() -> None:
    with TemporaryDirectory() as tmp:
        original_key = config.OPENROUTER_API_KEY
        original_db = config.DB_PATH
        original_webhook = config.SUPPORT_WEBHOOK_URL
        config.DB_PATH = Path(tmp) / "storage_test.db"
        config.OPENROUTER_API_KEY = ""
        config.SUPPORT_WEBHOOK_URL = ""
        p.reset_agent()
        db.init_db()
        try:
            test_schema()
            test_ticket_ids_unique_and_sequential()
            test_escalate_is_idempotent()
            test_multiple_sessions_isolated()
            test_persistence_after_restart()
            test_update_state_and_history()
            test_migration_adds_missing_columns()
            test_api_endpoints()
        finally:
            config.OPENROUTER_API_KEY = original_key
            config.DB_PATH = original_db
            config.SUPPORT_WEBHOOK_URL = original_webhook
        print("STORAGE TEST: PASS")


if __name__ == "__main__":
    run()
