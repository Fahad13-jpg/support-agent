"""SQLite storage: conversations, hand-off tickets, and numbers for the admin page."""
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, tenant TEXT NOT NULL, conversation TEXT NOT NULL,
    question TEXT NOT NULL, answer TEXT NOT NULL, tools TEXT NOT NULL,
    seconds REAL NOT NULL, tokens INTEGER NOT NULL, created TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_conversation ON messages (tenant, conversation);
CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY, tenant TEXT NOT NULL, conversation TEXT NOT NULL,
    summary TEXT NOT NULL, contact TEXT NOT NULL, created TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path):
        self.path = path
        with closing(self._connect()) as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def _write(self, sql: str, values: tuple) -> None:
        with closing(self._connect()) as db, db:
            db.execute(sql, values)

    def _read(self, sql: str, values: tuple) -> list[dict]:
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(sql, values)]

    def history(self, tenant: str, conversation: str, limit: int = 6) -> list[dict]:
        rows = self._read(
            "SELECT question, answer FROM messages WHERE tenant = ? AND conversation = ? ORDER BY id DESC LIMIT ?",
            (tenant, conversation, limit),
        )
        return rows[::-1]

    def save_message(self, tenant, conversation, question, answer, tools, seconds, tokens) -> None:
        self._write(
            "INSERT INTO messages (tenant, conversation, question, answer, tools, seconds, tokens, created) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (tenant, conversation, question, answer, ", ".join(tools), seconds, tokens, now()),
        )

    def open_ticket(self, tenant: str, conversation: str, summary: str, contact: str) -> str:
        ticket = f"T-{uuid.uuid4().hex[:8].upper()}"
        self._write(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)",
            (ticket, tenant, conversation, summary, contact, now()),
        )
        return ticket

    def overview(self, tenant: str) -> dict:
        numbers = self._read(
            "SELECT COUNT(*) AS messages, COUNT(DISTINCT conversation) AS conversations, "
            "ROUND(AVG(seconds), 1) AS average_seconds, COALESCE(SUM(tokens), 0) AS tokens "
            "FROM messages WHERE tenant = ?",
            (tenant,),
        )[0]
        handed = self._read(
            "SELECT COUNT(DISTINCT conversation) AS n FROM tickets WHERE tenant = ?", (tenant,)
        )[0]["n"]
        return {
            **numbers,
            "handed_off": handed,
            "tickets": self._read(
                "SELECT id, summary, contact, created FROM tickets WHERE tenant = ? ORDER BY created DESC LIMIT 20",
                (tenant,),
            ),
            "recent": self._read(
                "SELECT question, answer, tools, seconds, created FROM messages WHERE tenant = ? ORDER BY id DESC LIMIT 20",
                (tenant,),
            ),
        }
