from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path


class SessionStoreError(RuntimeError):
    """Raised for session persistence errors."""


class SessionNotFoundError(SessionStoreError):
    """Raised when a requested session does not exist."""


class SessionStore:
    def __init__(
        self,
        db_path: str,
        max_session_messages: int = 64,
        busy_timeout_ms: int = 5000,
    ) -> None:
        self.db_path = db_path
        self.max_session_messages = max(1, int(max_session_messages))
        self._lock = threading.Lock()

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id),
                    UNIQUE(session_id, seq)
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_seq ON messages(session_id, seq)"
            )

    def create_session(self, session_id: str | None = None) -> str:
        sid = session_id or str(uuid.uuid4())
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO sessions(id, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (sid, now, now),
            )
        return sid

    def session_exists(self, session_id: str) -> bool:
        row = self._conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return row is not None

    def append_message(self, session_id: str, role: str, content: str) -> None:
        if not self.session_exists(session_id):
            raise SessionNotFoundError(f"session '{session_id}' does not exist")

        with self._lock, self._conn:
            seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = int(seq_row["next_seq"])
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO messages(session_id, seq, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, next_seq, role, content, now),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, session_id),
            )
            self._prune_session_unlocked(session_id)

    def _prune_session_unlocked(self, session_id: str) -> None:
        self._conn.execute(
            """
            DELETE FROM messages
            WHERE id IN (
                SELECT id
                FROM messages
                WHERE session_id = ?
                ORDER BY seq DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (session_id, self.max_session_messages),
        )

    def get_messages(self, session_id: str) -> list[dict]:
        if not self.session_exists(session_id):
            raise SessionNotFoundError(f"session '{session_id}' does not exist")

        rows = self._conn.execute(
            """
            SELECT seq, role, content, created_at
            FROM messages
            WHERE session_id = ?
            ORDER BY seq ASC
            """,
            (session_id,),
        ).fetchall()
        return [
            {
                "seq": int(row["seq"]),
                "role": str(row["role"]),
                "content": str(row["content"]),
                "created_at": float(row["created_at"]),
            }
            for row in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()

