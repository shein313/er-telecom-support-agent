"""SQLite connection helper and schema.

A single database file holds three tables:

* ``sessions``  one row per chat session.
* ``messages``  the transcript, one row per turn.
* ``tickets``   escalations handed to a human.

The schema is created idempotently by :func:`init_db`, which every entry point
(API startup, eval harness, ``rag build``) calls before use.
"""

from __future__ import annotations

import sqlite3

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    state       TEXT NOT NULL DEFAULT 'open',   -- open | escalated | closed
    turns       INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    role        TEXT NOT NULL,                  -- user | assistant | system
    content     TEXT NOT NULL,
    intent      TEXT,
    sentiment   REAL,
    route       TEXT,
    citations   TEXT,                           -- JSON array of citation dicts
    created_at  TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions (id)
);

CREATE TABLE IF NOT EXISTS tickets (
    id             TEXT PRIMARY KEY,            -- e.g. ERT-000042
    session_id     TEXT NOT NULL,
    subject        TEXT NOT NULL,
    intent         TEXT,
    sentiment      REAL,
    priority       TEXT NOT NULL,               -- low | medium | high | urgent
    state          TEXT NOT NULL DEFAULT 'open',-- open | in_progress | resolved
    reason         TEXT,
    transcript     TEXT NOT NULL,               -- JSON array of {role, content}
    webhook_status TEXT NOT NULL DEFAULT 'pending',
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions (id)
);

"""

# Индексы создаются отдельно, уже после миграции колонок: на старой базе
# колонки state/created_at могли отсутствовать, и CREATE INDEX упал бы.
INDEXES = """
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id);
CREATE INDEX IF NOT EXISTS idx_tickets_session ON tickets (session_id);
CREATE INDEX IF NOT EXISTS idx_tickets_state ON tickets (state);
CREATE INDEX IF NOT EXISTS idx_tickets_created ON tickets (created_at);
"""

# Колонки, которые могли отсутствовать в базах, созданных более ранними
# версиями приложения. ``init_db`` добавляет их через ALTER TABLE, не трогая
# существующие строки. Это безопасная миграция «вперёд»: реальные заявки и
# история диалогов не удаляются и не перезаписываются.
_MIGRATION_COLUMNS: dict[str, dict[str, str]] = {
    "sessions": {
        "state": "TEXT NOT NULL DEFAULT 'open'",
        "turns": "INTEGER NOT NULL DEFAULT 0",
        "created_at": "TEXT NOT NULL DEFAULT ''",
        "updated_at": "TEXT NOT NULL DEFAULT ''",
    },
    "messages": {
        "intent": "TEXT",
        "sentiment": "REAL",
        "route": "TEXT",
        "citations": "TEXT",
        "created_at": "TEXT NOT NULL DEFAULT ''",
    },
    "tickets": {
        "subject": "TEXT NOT NULL DEFAULT ''",
        "intent": "TEXT",
        "sentiment": "REAL",
        "priority": "TEXT NOT NULL DEFAULT 'medium'",
        "state": "TEXT NOT NULL DEFAULT 'open'",
        "reason": "TEXT",
        "transcript": "TEXT NOT NULL DEFAULT '[]'",
        "webhook_status": "TEXT NOT NULL DEFAULT 'pending'",
        "created_at": "TEXT NOT NULL DEFAULT ''",
        "updated_at": "TEXT NOT NULL DEFAULT ''",
    },
}


def get_conn() -> sqlite3.Connection:
    """Open a connection to the configured database file.

    Reads ``config.DB_PATH`` on every call so tests and the eval harness can
    point the whole stack at a temporary database by reassigning it.
    """
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Добавить недостающие колонки в уже существующие таблицы.

    ``CREATE TABLE IF NOT EXISTS`` не меняет старую схему, поэтому база,
    созданная предыдущей версией, могла не иметь части колонок. Здесь они
    добавляются через ``ALTER TABLE ADD COLUMN`` с безопасными значениями по
    умолчанию. Существующие строки и данные не удаляются.
    """
    for table, columns in _MIGRATION_COLUMNS.items():
        existing = {
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if not existing:
            # Таблицы ещё нет — её создаст SCHEMA, миграция не нужна.
            continue
        for name, ddl in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


def init_db() -> None:
    """Create tables if they do not already exist and apply safe migrations."""
    conn = get_conn()
    try:
        conn.executescript(SCHEMA)
        _apply_migrations(conn)
        conn.executescript(INDEXES)
        conn.commit()
    finally:
        conn.close()
