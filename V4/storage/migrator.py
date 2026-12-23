"""Non-destructive, idempotent read-only V3 (and V1/V2) to V4 database migrator."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from V4.core.exceptions import MigrationError, StorageError
from V4.core.logging_utils import get_logger
from V4.core.schemas import (
    ChatRole,
    ChunkLevel,
    ChunkRecord,
    DocumentRecord,
    FileType,
    MigrationReport,
)
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore

logger = get_logger(__name__)

_LEGACY_FILE_TYPE_MAP: dict[str, FileType] = {
    "excel": FileType.XLSX,
    "xlsx": FileType.XLSX,
    "xls": FileType.XLSX,
    "csv": FileType.CSV,
    "txt": FileType.TEXT,
    "text": FileType.TEXT,
    "md": FileType.MARKDOWN,
    "markdown": FileType.MARKDOWN,
    "pdf": FileType.PDF,
    "docx": FileType.DOCX,
    "doc": FileType.DOCX,
    "py": FileType.PYTHON,
    "python": FileType.PYTHON,
    "js": FileType.JAVASCRIPT,
    "javascript": FileType.JAVASCRIPT,
    "ts": FileType.TYPESCRIPT,
    "typescript": FileType.TYPESCRIPT,
    "json": FileType.JSON,
    "html": FileType.HTML,
    "htm": FileType.HTML,
    "web": FileType.WEB,
    "url": FileType.WEB,
    "code": FileType.CODE,
}


def _map_legacy_file_type(raw: Optional[str]) -> FileType:
    """Map legacy V1/V2/V3 file_type strings to V4 ``FileType`` enum values."""
    if not raw:
        return FileType.TEXT
    normalized = str(raw).strip().lower()
    return _LEGACY_FILE_TYPE_MAP.get(normalized, FileType.OTHER)


def _parse_legacy_tags(raw: Optional[str]) -> list[str]:
    """Split comma-separated legacy tag string into a deduplicated list."""
    if not raw:
        return []
    result: list[str] = []
    seen: set[str] = set()
    for part in str(raw).split(","):
        cleaned = part.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            result.append(cleaned)
    return result


def _estimate_tokens(text: str) -> int:
    """Approximate token count offline from whitespace-delimited words."""
    if not text:
        return 0
    return max(1, len(text.split()))


def _parse_legacy_embedding(raw: Optional[str]) -> Optional[np.ndarray]:
    """Parse a legacy JSON embedding list into a validated 1D float32 array."""
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError("Legacy embedding JSON is not a non-empty list.")
    arr = np.asarray(parsed, dtype=np.float32)
    if arr.ndim != 1 or not bool(np.all(np.isfinite(arr))):
        raise ValueError("Legacy embedding array is not 1D finite float32.")
    return arr


def _map_legacy_role(raw: Optional[str], warnings: list[str]) -> ChatRole:
    """Map legacy chat role string to ``ChatRole`` enum."""
    normalized = (raw or "").strip().lower()
    if normalized == "user":
        return ChatRole.USER
    if normalized == "assistant":
        return ChatRole.ASSISTANT
    if normalized == "system":
        return ChatRole.SYSTEM
    warnings.append(f"Unknown legacy chat role '{raw}'; defaulted to 'user'.")
    return ChatRole.USER


class LegacyV3Migrator:
    """Read-only, idempotent migrator from legacy SQLite knowledge_base.db to V4."""

    def __init__(
        self,
        source_db_path: Union[str, Path],
        target_db: Union[DatabaseManager, str, Path],
    ) -> None:
        self.source_db_path: Path = Path(source_db_path)
        if isinstance(target_db, DatabaseManager):
            self.target_db: DatabaseManager = target_db
            self._owns_target: bool = False
        else:
            self.target_db = DatabaseManager(target_db)
            self._owns_target = True

    def migrate(self, collection_id: str = "default") -> MigrationReport:
        """Migrate documents, parent/child chunks, embeddings, and chat history into V4.

        The source SQLite file is opened strictly in read-only URI mode (``?mode=ro``)
        and is never modified. Repeated invocations targeting the same database and
        collection are idempotent.

        Args:
            collection_id: Target V4 collection ID (created automatically if missing).

        Returns:
            Structured ``MigrationReport`` summarizing counts, warnings, and latency.

        Raises:
            MigrationError: If the source database does not exist, cannot be opened,
                lacks a ``documents`` table, or fails during migration.
        """
        t0 = time.perf_counter()
        warnings: list[str] = []

        if not self.source_db_path.is_file():
            raise MigrationError(
                f"Legacy source database not found: {self.source_db_path}",
                details={"source_db": str(self.source_db_path)},
            )

        resolved_source = self.source_db_path.resolve()
        source_uri = f"file:{resolved_source.as_posix()}?mode=ro"

        src_conn: Optional[sqlite3.Connection] = None
        try:
            src_conn = sqlite3.connect(source_uri, uri=True)
            src_conn.row_factory = sqlite3.Row

            tables = {
                str(r["name"])
                for r in src_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "documents" not in tables:
                raise MigrationError(
                    "Legacy database does not contain a 'documents' table.",
                    details={"source_db": str(resolved_source), "tables": sorted(tables)},
                )

            if self.target_db.get_collection(collection_id) is None:
                self.target_db.create_collection(
                    name=collection_id,
                    description=f"Migrated legacy collection '{collection_id}'",
                    collection_id=collection_id,
                )

            docs_migrated, parents_migrated, children_migrated = self._migrate_documents(
                src_conn=src_conn,
                collection_id=collection_id,
                warnings=warnings,
            )

            sessions_migrated, messages_migrated = self._migrate_chat_history(
                src_conn=src_conn,
                tables=tables,
                collection_id=collection_id,
                warnings=warnings,
            )

        except MigrationError:
            raise
        except (sqlite3.Error, StorageError, OSError) as exc:
            raise MigrationError(
                f"Failed to migrate legacy database '{self.source_db_path}': {exc}",
                details={"source_db": str(self.source_db_path), "error": str(exc)},
            ) from exc
        finally:
            if src_conn is not None:
                src_conn.close()

        duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return MigrationReport(
            source_db=str(resolved_source),
            target_db=self.target_db.db_path,
            collection_id=collection_id,
            documents_migrated=docs_migrated,
            parents_migrated=parents_migrated,
            children_migrated=children_migrated,
            sessions_migrated=sessions_migrated,
            messages_migrated=messages_migrated,
            warnings=warnings,
            duration_ms=duration_ms,
        )

    def _migrate_documents(
        self,
        src_conn: sqlite3.Connection,
        collection_id: str,
        warnings: list[str],
    ) -> tuple[int, int, int]:
        col_names = {
            str(r["name"])
            for r in src_conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        rows = src_conn.execute("SELECT * FROM documents ORDER BY id ASC").fetchall()

        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            row_dict = dict(row)
            raw_source = str(row_dict.get("source_file") or "").strip()
            raw_title = str(row_dict.get("title") or "").strip()
            if raw_source:
                source_key = raw_source
            elif raw_title:
                source_key = raw_title.split(" - ")[0].strip() or f"legacy_doc_{row_dict.get('id')}"
            else:
                source_key = f"legacy_doc_{row_dict.get('id')}"
            grouped[source_key].append(row_dict)

        docs_migrated = 0
        parents_migrated = 0
        children_migrated = 0

        for source_key, group_rows in grouped.items():
            group_rows.sort(key=lambda r: int(r.get("id") or 0))
            first = group_rows[0]
            file_type = _map_legacy_file_type(
                first.get("file_type") if "file_type" in col_names else None
            )

            # Collect tags & summary across rows of the same document.
            all_tags: list[str] = []
            seen_tags: set[str] = set()
            summary = ""
            hasher = hashlib.sha256()
            hasher.update(f"{source_key}|{file_type.value}".encode("utf-8"))
            total_bytes = 0

            for r in group_rows:
                content = str(r.get("content") or "")
                total_bytes += len(content.encode("utf-8"))
                hasher.update(b"\x00")
                hasher.update(str(r.get("id") or "").encode("utf-8"))
                hasher.update(b":")
                hasher.update(content.encode("utf-8"))
                if not summary and r.get("summary"):
                    summary = str(r["summary"]).strip()
                if r.get("tags"):
                    for tag in _parse_legacy_tags(str(r["tags"])):
                        if tag.lower() not in seen_tags:
                            seen_tags.add(tag.lower())
                            all_tags.append(tag)

            sha256_hex = hasher.hexdigest()
            existing_doc = self.target_db.find_document_by_sha256(
                collection_id, sha256_hex
            )
            if existing_doc is not None:
                continue

            doc_id = (
                "legacy_doc_"
                + hashlib.sha256(
                    f"{collection_id}:{source_key}:{sha256_hex}".encode("utf-8")
                ).hexdigest()[:16]
            )
            filename = Path(source_key).name or source_key

            doc_record = DocumentRecord(
                id=doc_id,
                collection_id=collection_id,
                source_path=source_key,
                filename=filename,
                file_type=file_type,
                sha256=sha256_hex,
                byte_size=total_bytes,
                title=filename,
                summary=summary,
                tags=all_tags,
                metadata={"migrated_from": "legacy_v3", "legacy_row_count": len(group_rows)},
            )
            self.target_db.upsert_document(doc_record)
            docs_migrated += 1

            has_is_parent = "is_parent" in col_names
            parent_rows: list[dict[str, Any]] = []
            child_rows: list[dict[str, Any]] = []
            for r in group_rows:
                is_parent_val = int(r.get("is_parent") or 0) if has_is_parent else 0
                if is_parent_val == 1:
                    parent_rows.append(r)
                else:
                    child_rows.append(r)

            parent_id_map: dict[int, str] = {}
            parent_chunks: list[ChunkRecord] = []
            parent_embeddings: dict[str, np.ndarray] = {}

            for p_idx, prow in enumerate(parent_rows):
                old_id = int(prow["id"])
                new_pid = f"legacy_p_{doc_id}_{old_id}"
                parent_id_map[old_id] = new_pid
                content = str(prow.get("content") or "")
                section_path = str(prow.get("title") or "")
                parent_chunks.append(
                    ChunkRecord(
                        id=new_pid,
                        document_id=doc_id,
                        collection_id=collection_id,
                        parent_id=None,
                        level=ChunkLevel.PARENT,
                        chunk_index=p_idx,
                        content=content,
                        token_count=_estimate_tokens(content),
                        section_path=section_path,
                        source_file=filename,
                        file_type=file_type,
                        metadata={"legacy_id": old_id},
                    )
                )
                raw_emb = prow.get("embedding")
                if raw_emb:
                    try:
                        vec = _parse_legacy_embedding(str(raw_emb))
                        if vec is not None:
                            parent_embeddings[new_pid] = vec
                    except (ValueError, json.JSONDecodeError) as exc:
                        warnings.append(
                            f"Invalid embedding JSON on legacy parent id={old_id}: {exc}"
                        )

            if parent_chunks:
                self.target_db.insert_chunks(parent_chunks, embeddings=parent_embeddings)
                parents_migrated += len(parent_chunks)

            child_chunks: list[ChunkRecord] = []
            child_embeddings: dict[str, np.ndarray] = {}
            for c_idx, crow in enumerate(child_rows):
                old_id = int(crow["id"])
                new_cid = f"legacy_c_{doc_id}_{old_id}"
                old_parent_id = crow.get("parent_id")
                mapped_parent_id: Optional[str] = None
                if old_parent_id is not None:
                    try:
                        old_pid_int = int(old_parent_id)
                    except (TypeError, ValueError):
                        old_pid_int = -1
                    if old_pid_int in parent_id_map:
                        mapped_parent_id = parent_id_map[old_pid_int]
                    else:
                        warnings.append(
                            f"Orphan child chunk legacy id={old_id} references missing "
                            f"parent_id={old_parent_id}; migrated with parent_id=None."
                        )

                content = str(crow.get("content") or "")
                section_path = str(crow.get("title") or "")
                child_chunks.append(
                    ChunkRecord(
                        id=new_cid,
                        document_id=doc_id,
                        collection_id=collection_id,
                        parent_id=mapped_parent_id,
                        level=ChunkLevel.CHILD,
                        chunk_index=c_idx,
                        content=content,
                        token_count=_estimate_tokens(content),
                        section_path=section_path,
                        source_file=filename,
                        file_type=file_type,
                        metadata={"legacy_id": old_id},
                    )
                )
                raw_emb = crow.get("embedding")
                if raw_emb:
                    try:
                        vec = _parse_legacy_embedding(str(raw_emb))
                        if vec is not None:
                            child_embeddings[new_cid] = vec
                    except (ValueError, json.JSONDecodeError) as exc:
                        warnings.append(
                            f"Invalid embedding JSON on legacy child id={old_id}: {exc}"
                        )

            if child_chunks:
                self.target_db.insert_chunks(child_chunks, embeddings=child_embeddings)
                children_migrated += len(child_chunks)

        return docs_migrated, parents_migrated, children_migrated

    def _migrate_chat_history(
        self,
        src_conn: sqlite3.Connection,
        tables: set[str],
        collection_id: str,
        warnings: list[str],
    ) -> tuple[int, int]:
        if "chat_sessions" not in tables:
            warnings.append(
                "Legacy database has no 'chat_sessions' table; skipped chat migration."
            )
            return 0, 0

        memory = ChatMemoryStore(self.target_db)
        sessions_migrated = 0
        messages_migrated = 0

        session_rows = src_conn.execute(
            "SELECT * FROM chat_sessions ORDER BY created_at ASC"
        ).fetchall()
        for srow in session_rows:
            sid = str(srow["id"])
            title = str(srow["title"] or "Eski Sohbet")
            if memory.get_session(sid) is None:
                memory.create_session(
                    title=title,
                    collection_id=collection_id,
                    session_id=sid,
                )
                sessions_migrated += 1

        if "chat_messages" not in tables:
            warnings.append(
                "Legacy database has no 'chat_messages' table; skipped message migration."
            )
            return sessions_migrated, 0

        msg_rows = src_conn.execute(
            "SELECT * FROM chat_messages ORDER BY id ASC"
        ).fetchall()

        existing_traces_by_session: dict[str, set[str]] = {}
        for mrow in msg_rows:
            old_msg_id = int(mrow["id"])
            sid = str(mrow["session_id"])
            trace_marker = f"legacy_v3_msg_{old_msg_id}"

            if memory.get_session(sid) is None:
                warnings.append(
                    f"Orphan chat message id={old_msg_id} references missing session '{sid}'; "
                    "created placeholder session."
                )
                memory.create_session(
                    title="Eski Sohbet",
                    collection_id=collection_id,
                    session_id=sid,
                )
                sessions_migrated += 1

            if sid not in existing_traces_by_session:
                existing_msgs = memory.get_messages(sid)
                existing_traces_by_session[sid] = {
                    m.trace_id for m in existing_msgs if m.trace_id is not None
                }

            if trace_marker in existing_traces_by_session[sid]:
                continue

            role = _map_legacy_role(mrow["role"], warnings)
            content = str(mrow["content"] or "")
            memory.add_message(
                session_id=sid,
                role=role,
                content=content,
                citations=[],
                trace_id=trace_marker,
            )
            existing_traces_by_session[sid].add(trace_marker)
            messages_migrated += 1

        return sessions_migrated, messages_migrated


def migrate_v3_to_v4(
    source_db_path: Union[str, Path],
    target_db_path: Union[str, Path],
    collection_id: str = "default",
) -> MigrationReport:
    """Convenience wrapper migrating a legacy V3 SQLite database to a V4 database file."""
    migrator = LegacyV3Migrator(source_db_path=source_db_path, target_db=target_db_path)
    return migrator.migrate(collection_id=collection_id)


__all__ = [
    "LegacyV3Migrator",
    "migrate_v3_to_v4",
]
