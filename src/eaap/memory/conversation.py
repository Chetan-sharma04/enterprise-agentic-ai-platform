"""SQLite persistence layer for conversations, workflow executions, audit events, and memory."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from eaap.core.security import redact_sensitive_text


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class SQLiteMemoryStore:
    """Thread-safe local SQLite store supporting Layer 6 persistence and Layer 7 audit logs."""

    def __init__(self, db_path: str = "./data/eaap.db") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    execution_id TEXT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(conversation_id)
                );

                CREATE TABLE IF NOT EXISTS executions (
                    execution_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    approval_status TEXT NOT NULL,
                    total_duration_ms REAL NOT NULL DEFAULT 0.0,
                    state_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    execution_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS long_term_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    source_execution_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS graph_checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint_blob BLOB NOT NULL,
                    metadata_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS graph_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value_blob BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );

                CREATE TABLE IF NOT EXISTS graph_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );
                """
            )

    def ping(self) -> bool:
        """Verify SQLite connection health."""
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return row is not None and row[0] == 1

    def ensure_conversation(self, conversation_id: str, title: str) -> None:
        """Create conversation record if missing, or refresh its updated timestamp."""
        now = _utc_now_iso()
        safe_title = redact_sensitive_text(title)[:120]
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT conversation_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing is None:
                self._conn.execute(
                    """
                    INSERT INTO conversations (conversation_id, title, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (conversation_id, safe_title, now, now),
                )
            else:
                self._conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                    (now, conversation_id),
                )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        execution_id: str | None = None,
    ) -> int:
        """Persist a short-term conversation message."""
        now = _utc_now_iso()
        self.ensure_conversation(conversation_id, content or "Conversation")
        safe_content = redact_sensitive_text(content)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO messages (conversation_id, execution_id, role, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, execution_id, role, safe_content, now),
            )
            return int(cursor.lastrowid or 0)

    def get_recent_messages(self, conversation_id: str, limit: int = 10) -> list[dict[str, Any]]:
        """Retrieve the most recent messages for a conversation in chronological order."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, conversation_id, execution_id, role, content, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def save_execution(self, record: dict[str, Any]) -> None:
        """Upsert a workflow execution record and its serialized state snapshot."""
        now = _utc_now_iso()
        created_at = str(record.get("created_at") or now)
        updated_at = str(record.get("updated_at") or now)
        serialized = json.dumps(record, default=str)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO executions (
                    execution_id, request_id, conversation_id, status, provider, model,
                    user_query, approval_status, total_duration_ms, state_json,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(execution_id) DO UPDATE SET
                    status = excluded.status,
                    approval_status = excluded.approval_status,
                    total_duration_ms = excluded.total_duration_ms,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (
                    record["execution_id"],
                    record["request_id"],
                    record["conversation_id"],
                    record["status"],
                    record["provider"],
                    record["model"],
                    record["user_query"],
                    record.get("approval_status", "not_required"),
                    float(record.get("total_duration_ms", 0.0)),
                    serialized,
                    created_at,
                    updated_at,
                ),
            )

    def get_execution(self, execution_id: str) -> dict[str, Any] | None:
        """Retrieve full execution record by ID."""
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM executions WHERE execution_id = ?",
                (execution_id,),
            ).fetchone()
        if row is None:
            return None
        data: dict[str, Any] = json.loads(row["state_json"])
        return data

    def list_executions(
        self,
        conversation_id: str | None = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """List recent executions globally or scoped to a conversation."""
        with self._lock:
            if conversation_id:
                rows = self._conn.execute(
                    """
                    SELECT execution_id, conversation_id, status, provider, model,
                           user_query, approval_status, total_duration_ms, created_at, updated_at
                    FROM executions
                    WHERE conversation_id = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (conversation_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT execution_id, conversation_id, status, provider, model,
                           user_query, approval_status, total_duration_ms, created_at, updated_at
                    FROM executions
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def record_audit_event(
        self,
        execution_id: str,
        event_type: str,
        actor: str,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a structured security/observability audit event."""
        now = _utc_now_iso()
        clean_details = json.loads(redact_sensitive_text(json.dumps(details or {}, default=str)))
        details_json = json.dumps(clean_details)
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO audit_events (execution_id, event_type, actor, details_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (execution_id, event_type, actor, details_json, now),
            )
            event_id = int(cursor.lastrowid or 0)
        return {
            "id": event_id,
            "execution_id": execution_id,
            "event_type": event_type,
            "actor": actor,
            "details": clean_details,
            "created_at": now,
        }

    def get_audit_events(self, execution_id: str) -> list[dict[str, Any]]:
        """Return ordered audit trail for a workflow execution."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, execution_id, event_type, actor, details_json, created_at
                FROM audit_events
                WHERE execution_id = ?
                ORDER BY id ASC
                """,
                (execution_id,),
            ).fetchall()
        events: list[dict[str, Any]] = []
        for row in rows:
            events.append(
                {
                    "id": row["id"],
                    "execution_id": row["execution_id"],
                    "event_type": row["event_type"],
                    "actor": row["actor"],
                    "details": json.loads(row["details_json"]),
                    "created_at": row["created_at"],
                }
            )
        return events

    def add_long_term_memory(self, topic: str, summary: str, source_execution_id: str) -> None:
        """Persist distilled insight into long-term SQLite memory."""
        now = _utc_now_iso()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO long_term_memory (topic, summary, source_execution_id, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    redact_sensitive_text(topic)[:160],
                    redact_sensitive_text(summary)[:1200],
                    source_execution_id,
                    now,
                ),
            )

    def search_long_term_memory(self, query: str, limit: int = 3) -> list[dict[str, Any]]:
        """Perform lightweight keyword retrieval across distilled long-term memories."""
        tokens = [tok.lower() for tok in query.split() if len(tok) >= 4][:6]
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, topic, summary, source_execution_id, created_at
                FROM long_term_memory
                ORDER BY id DESC
                LIMIT 50
                """
            ).fetchall()
        scored: list[tuple[int, dict[str, Any]]] = []
        for row in rows:
            record = dict(row)
            haystack = f"{record['topic']} {record['summary']}".lower()
            score = sum(1 for tok in tokens if tok in haystack)
            if score > 0 or not tokens:
                scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def create_checkpointer(self) -> Any:
        """Return a durable SQLite LangGraph checkpointer sharing this database."""
        from eaap.memory.checkpointer import SQLiteCheckpointSaver

        return SQLiteCheckpointSaver(self._conn, self._lock)
