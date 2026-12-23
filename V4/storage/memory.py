"""Persistent conversation session and citation-aware chat message store."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Optional

from V4.core.exceptions import StorageError
from V4.core.logging_utils import get_logger
from V4.core.schemas import ChatMessage, ChatRole, ChatSession, Citation
from V4.storage.database import DatabaseManager, _iso_to_dt, _utc_now_iso

logger = get_logger(__name__)


class ChatMemoryStore:
    """SQLite-backed store for multi-session conversation history with citations."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db: DatabaseManager = db

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> ChatSession:
        return ChatSession(
            id=str(row["id"]),
            title=str(row["title"]),
            collection_id=str(row["collection_id"]),
            created_at=_iso_to_dt(str(row["created_at"])),
            updated_at=_iso_to_dt(str(row["updated_at"])),
            message_count=int(row["message_count"]),
        )

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> ChatMessage:
        raw_citations = json.loads(row["citations_json"] or "[]")
        citations = [Citation.model_validate(item) for item in raw_citations]
        return ChatMessage(
            id=int(row["id"]),
            session_id=str(row["session_id"]),
            role=ChatRole(str(row["role"])),
            content=str(row["content"]),
            citations=citations,
            trace_id=str(row["trace_id"]) if row["trace_id"] is not None else None,
            created_at=_iso_to_dt(str(row["created_at"])),
        )

    def create_session(
        self,
        title: str = "Yeni Sohbet",
        collection_id: str = "default",
        session_id: Optional[str] = None,
    ) -> ChatSession:
        """Create and persist a new chat session."""
        sid = session_id.strip() if session_id else f"sess_{uuid.uuid4().hex[:16]}"
        if not sid:
            raise StorageError("Session ID must not be empty.")
        clean_title = title.strip() or "Yeni Sohbet"
        now_iso = _utc_now_iso()

        with self.db._connect() as conn:
            existing = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id = ?",
                (sid,),
            ).fetchone()
            if existing is not None:
                raise StorageError(
                    f"Chat session '{sid}' already exists.",
                    details={"session_id": sid},
                )
            conn.execute(
                """
                INSERT INTO chat_sessions (id, title, collection_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, clean_title, collection_id, now_iso, now_iso),
            )

        now_dt = _iso_to_dt(now_iso)
        return ChatSession(
            id=sid,
            title=clean_title,
            collection_id=collection_id,
            created_at=now_dt,
            updated_at=now_dt,
            message_count=0,
        )

    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Fetch a single chat session with its current message count."""
        with self.db._connect(readonly=True) as conn:
            row = conn.execute(
                """
                SELECT
                    s.id,
                    s.title,
                    s.collection_id,
                    s.created_at,
                    s.updated_at,
                    (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                FROM chat_sessions s
                WHERE s.id = ?
                """,
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row is not None else None

    def list_sessions(
        self,
        collection_id: Optional[str] = None,
        limit: int = 50,
    ) -> list[ChatSession]:
        """List chat sessions ordered by ``updated_at DESC``."""
        if limit <= 0:
            return []
        with self.db._connect(readonly=True) as conn:
            if collection_id is not None:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        s.title,
                        s.collection_id,
                        s.created_at,
                        s.updated_at,
                        (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                    FROM chat_sessions s
                    WHERE s.collection_id = ?
                    ORDER BY s.updated_at DESC, s.rowid DESC
                    LIMIT ?
                    """,
                    (collection_id, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT
                        s.id,
                        s.title,
                        s.collection_id,
                        s.created_at,
                        s.updated_at,
                        (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.id) AS message_count
                    FROM chat_sessions s
                    ORDER BY s.updated_at DESC, s.rowid DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [self._row_to_session(row) for row in rows]

    def rename_session(self, session_id: str, new_title: str) -> bool:
        """Update the title of an existing chat session."""
        clean_title = new_title.strip()
        if not clean_title:
            raise StorageError("New session title must not be empty.")
        now_iso = _utc_now_iso()
        with self.db._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE chat_sessions
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_title, now_iso, session_id),
            )
            return cursor.rowcount > 0

    def delete_session(self, session_id: str) -> bool:
        """Delete a chat session and cascade-delete all its messages."""
        with self.db._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM chat_sessions WHERE id = ?",
                (session_id,),
            )
            return cursor.rowcount > 0

    def add_message(
        self,
        session_id: str,
        role: ChatRole,
        content: str,
        citations: Optional[list[Citation]] = None,
        trace_id: Optional[str] = None,
    ) -> ChatMessage:
        """Append a message to an existing session and update ``updated_at``."""
        citation_list = list(citations) if citations else []
        citations_json = json.dumps(
            [c.model_dump(mode="json") for c in citation_list],
            ensure_ascii=False,
        )
        now_iso = _utc_now_iso()

        with self.db._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM chat_sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if exists is None:
                raise StorageError(
                    f"Chat session '{session_id}' does not exist.",
                    details={"session_id": session_id},
                )

            cursor = conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, role, content, citations_json, trace_id, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role.value,
                    content,
                    citations_json,
                    trace_id,
                    now_iso,
                ),
            )
            msg_id = int(cursor.lastrowid)
            conn.execute(
                "UPDATE chat_sessions SET updated_at = ? WHERE id = ?",
                (now_iso, session_id),
            )

        return ChatMessage(
            id=msg_id,
            session_id=session_id,
            role=role,
            content=content,
            citations=citation_list,
            trace_id=trace_id,
            created_at=_iso_to_dt(now_iso),
        )

    def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None,
    ) -> list[ChatMessage]:
        """Retrieve messages for a session in chronological order.

        When ``limit`` is provided, returns the most recent ``limit`` messages
        in chronological (``id ASC``) order.
        """
        if limit is not None and limit <= 0:
            return []

        with self.db._connect(readonly=True) as conn:
            if limit is None:
                rows = conn.execute(
                    """
                    SELECT * FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM chat_messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) recent
                    ORDER BY id ASC
                    """,
                    (session_id, int(limit)),
                ).fetchall()
        return [self._row_to_message(row) for row in rows]

    def get_recent_history_dicts(
        self,
        session_id: str,
        max_turns: int = 6,
    ) -> list[dict[str, str]]:
        """Return the most recent ``max_turns * 2`` messages as OpenAI-style dicts."""
        if max_turns <= 0:
            return []
        messages = self.get_messages(session_id, limit=int(max_turns) * 2)
        return [{"role": msg.role.value, "content": msg.content} for msg in messages]


__all__ = ["ChatMemoryStore"]
