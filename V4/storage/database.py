"""SQLite WAL + FTS5 + BLOB persistence manager for Microsoft Foundry Local RAG V4.0."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Optional, Union

import numpy as np

from V4.core.config import StorageConfig
from V4.core.exceptions import StorageError
from V4.core.logging_utils import get_logger
from V4.core.schemas import (
    ChunkLevel,
    ChunkRecord,
    CollectionInfo,
    DocumentRecord,
    FileType,
    SearchFilter,
    TabularDatasetRecord,
)
from V4.storage.vector_index import serialize_vector

logger = get_logger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FTS_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    flags=re.IGNORECASE,
)
_READONLY_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", flags=re.IGNORECASE)

_RESERVED_TABLES: frozenset[str] = frozenset(
    {
        "collections",
        "documents",
        "chunks",
        "chunks_fts",
        "chunks_fts_data",
        "chunks_fts_idx",
        "chunks_fts_content",
        "chunks_fts_docsize",
        "chunks_fts_config",
        "tabular_datasets",
        "query_cache",
        "chat_sessions",
        "chat_messages",
        "sqlite_sequence",
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "sqlite_temp_schema",
    }
)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _dt_to_iso(value: datetime) -> str:
    """Serialize a datetime object into a UTC ISO-8601 string."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _iso_to_dt(raw: str) -> datetime:
    """Parse an ISO-8601 or SQLite timestamp string into a UTC datetime."""
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _parse_file_type(raw: str) -> FileType:
    """Convert stored file type string to FileType enum safely."""
    try:
        return FileType(raw)
    except ValueError:
        return FileType.OTHER


def _strip_sql_string_literals(sql: str) -> str:
    """Replace single-quoted SQL string literals with empty quotes for validation."""
    return re.sub(r"'(?:''|[^'])*'", "''", sql)


def _validate_table_identifier(name: str) -> str:
    """Validate that a physical SQLite table name is safe and non-reserved."""
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise StorageError(
            f"Invalid tabular table name '{name}'. Must match ^[A-Za-z_][A-Za-z0-9_]*$.",
            details={"table_name": str(name)},
        )
    lower = name.lower()
    if lower in _RESERVED_TABLES or lower.startswith("sqlite_"):
        raise StorageError(
            f"Table name '{name}' conflicts with a reserved system table.",
            details={"table_name": name},
        )
    return name


def _normalize_column_identifier(name: str, existing: set[str], idx: int) -> str:
    """Validate or normalize a column name into a safe SQLite identifier."""
    if not isinstance(name, str) or not name.strip():
        raise StorageError(
            f"Invalid empty column name at index {idx}.",
            details={"column_index": idx},
        )
    cleaned = name.strip()
    if not _IDENT_RE.match(cleaned):
        cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", cleaned).strip("_")
        if not cleaned:
            raise StorageError(
                f"Column name '{name}' cannot be normalized to a valid SQL identifier.",
                details={"column_name": name},
            )
        if cleaned[0].isdigit():
            cleaned = f"col_{cleaned}"
    base = cleaned
    suffix = 2
    while cleaned.lower() in existing:
        cleaned = f"{base}_{suffix}"
        suffix += 1
    existing.add(cleaned.lower())
    return cleaned


def _sqlite_column_type(type_hint: str) -> str:
    """Map a logical column type hint to a SQLite column affinity."""
    normalized = (type_hint or "").strip().lower()
    if normalized in {"int", "integer", "bigint", "smallint", "bool", "boolean"}:
        return "INTEGER"
    if normalized in {"float", "real", "double", "numeric", "decimal", "number"}:
        return "REAL"
    return "TEXT"


def _build_safe_fts_query(query: str) -> str:
    """Convert arbitrary user input into a syntax-safe FTS5 MATCH expression."""
    if not query or not query.strip():
        return ""
    tokens = _FTS_TOKEN_RE.findall(query)
    unique_tokens: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        lowered = token.lower()
        if lowered and lowered not in seen:
            seen.add(lowered)
            escaped = token.replace('"', '""')
            unique_tokens.append(f'"{escaped}"')
    return " OR ".join(unique_tokens)


class DatabaseManager:
    """Thread-safe SQLite WAL + FTS5 + BLOB storage engine for V4.0."""

    def __init__(
        self,
        db_path: Union[str, Path, StorageConfig],
        wal_mode: Optional[bool] = None,
    ) -> None:
        if isinstance(db_path, StorageConfig):
            self.db_path: str = str(db_path.db_path)
            self.wal_mode: bool = (
                db_path.wal_mode if wal_mode is None else bool(wal_mode)
            )
        else:
            self.db_path = str(db_path)
            self.wal_mode = True if wal_mode is None else bool(wal_mode)

        self._is_memory: bool = self.db_path == ":memory:"
        self._lock: threading.RLock = threading.RLock()
        self._mem_conn: Optional[sqlite3.Connection] = None

        if not self._is_memory:
            parent_dir = Path(self.db_path).parent
            if str(parent_dir) not in {"", "."}:
                parent_dir.mkdir(parents=True, exist_ok=True)

        self.init_schema()

    def __enter__(self) -> DatabaseManager:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        self.close()
        return False

    def close(self) -> None:
        """Close any persistent in-memory SQLite connection."""
        with self._lock:
            if self._mem_conn is not None:
                try:
                    self._mem_conn.close()
                except sqlite3.Error as exc:
                    logger.warning("Failed to close in-memory connection: %s", exc)
                finally:
                    self._mem_conn = None

    @contextmanager
    def _connect(self, readonly: bool = False) -> Iterator[sqlite3.Connection]:
        """Yield a properly configured SQLite connection and close it cleanly."""
        with self._lock:
            conn: Optional[sqlite3.Connection] = None
            should_close = not self._is_memory
            try:
                if self._is_memory:
                    if self._mem_conn is None:
                        self._mem_conn = sqlite3.connect(
                            ":memory:",
                            timeout=30.0,
                            check_same_thread=False,
                        )
                        self._mem_conn.row_factory = sqlite3.Row
                    conn = self._mem_conn
                else:
                    conn = sqlite3.connect(
                        self.db_path,
                        timeout=30.0,
                        check_same_thread=False,
                    )
                    conn.row_factory = sqlite3.Row

                conn.execute("PRAGMA foreign_keys = ON")
                conn.execute("PRAGMA busy_timeout = 5000")

                if not self._is_memory and self.wal_mode and not readonly:
                    conn.execute("PRAGMA journal_mode = WAL")
                    conn.execute("PRAGMA synchronous = NORMAL")

                if readonly:
                    conn.execute("PRAGMA query_only = ON")

                yield conn

                if not readonly:
                    conn.commit()
            except StorageError:
                if conn is not None and not readonly:
                    conn.rollback()
                raise
            except sqlite3.Error as exc:
                if conn is not None and not readonly:
                    conn.rollback()
                raise StorageError(
                    f"SQLite operation failed: {exc}",
                    details={"db_path": self.db_path, "error": str(exc)},
                ) from exc
            finally:
                if conn is not None:
                    if readonly and self._is_memory:
                        try:
                            conn.execute("PRAGMA query_only = OFF")
                        except sqlite3.Error:
                            pass
                    if should_close:
                        conn.close()

    def init_schema(self) -> None:
        """Create all V4 tables, indexes, FTS5 virtual table, and default collection."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    name TEXT UNIQUE NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    version INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                    source_path TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    byte_size INTEGER NOT NULL DEFAULT 0,
                    title TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_collection_sha256
                    ON documents(collection_id, sha256);
                CREATE INDEX IF NOT EXISTS idx_documents_collection_source
                    ON documents(collection_id, source_path);
                CREATE INDEX IF NOT EXISTS idx_documents_collection_file_type
                    ON documents(collection_id, file_type);

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                    parent_id TEXT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                    level TEXT NOT NULL CHECK(level IN ('parent', 'child')),
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    section_path TEXT NOT NULL DEFAULT '',
                    page_number INTEGER NULL,
                    line_start INTEGER NULL,
                    line_end INTEGER NULL,
                    source_file TEXT NOT NULL DEFAULT '',
                    file_type TEXT NOT NULL DEFAULT 'text',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    embedding BLOB NULL,
                    embedding_dim INTEGER NULL
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_collection_level
                    ON chunks(collection_id, level);
                CREATE INDEX IF NOT EXISTS idx_chunks_document_level_index
                    ON chunks(document_id, level, chunk_index);
                CREATE INDEX IF NOT EXISTS idx_chunks_parent_id
                    ON chunks(parent_id);

                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    collection_id UNINDEXED,
                    level UNINDEXED,
                    source_file,
                    section_path,
                    content,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS tabular_datasets (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
                    table_name TEXT NOT NULL UNIQUE,
                    source_file TEXT NOT NULL,
                    sheet_name TEXT NULL,
                    columns_json TEXT NOT NULL,
                    column_types_json TEXT NOT NULL,
                    row_count INTEGER NOT NULL DEFAULT 0,
                    sample_rows_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS query_cache (
                    cache_key TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    collection_version INTEGER NOT NULL,
                    query_text TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    collection_id TEXT NOT NULL DEFAULT 'default',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    trace_id TEXT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO collections (id, name, description, version, created_at)
                VALUES ('default', 'default', 'Default knowledge base collection', 1, ?)
                """,
                (_utc_now_iso(),),
            )
        logger.debug("Initialized V4 database schema at %s", self.db_path)

    # ------------------------------------------------------------------
    # Row deserialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=str(row["id"]),
            collection_id=str(row["collection_id"]),
            source_path=str(row["source_path"]),
            filename=str(row["filename"]),
            file_type=_parse_file_type(str(row["file_type"])),
            sha256=str(row["sha256"]),
            byte_size=int(row["byte_size"]),
            title=str(row["title"]),
            summary=str(row["summary"]),
            tags=json.loads(row["tags_json"] or "[]"),
            metadata=json.loads(row["metadata_json"] or "{}"),
            created_at=_iso_to_dt(str(row["created_at"])),
            updated_at=_iso_to_dt(str(row["updated_at"])),
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            id=str(row["id"]),
            document_id=str(row["document_id"]),
            collection_id=str(row["collection_id"]),
            parent_id=str(row["parent_id"]) if row["parent_id"] is not None else None,
            level=ChunkLevel(str(row["level"])),
            chunk_index=int(row["chunk_index"]),
            content=str(row["content"]),
            token_count=int(row["token_count"]),
            section_path=str(row["section_path"]),
            page_number=int(row["page_number"]) if row["page_number"] is not None else None,
            line_start=int(row["line_start"]) if row["line_start"] is not None else None,
            line_end=int(row["line_end"]) if row["line_end"] is not None else None,
            source_file=str(row["source_file"]),
            file_type=_parse_file_type(str(row["file_type"])),
            metadata=json.loads(row["metadata_json"] or "{}"),
        )

    @staticmethod
    def _row_to_tabular(row: sqlite3.Row) -> TabularDatasetRecord:
        return TabularDatasetRecord(
            id=str(row["id"]),
            document_id=str(row["document_id"]),
            collection_id=str(row["collection_id"]),
            table_name=str(row["table_name"]),
            source_file=str(row["source_file"]),
            sheet_name=str(row["sheet_name"]) if row["sheet_name"] is not None else None,
            columns=json.loads(row["columns_json"] or "[]"),
            column_types=json.loads(row["column_types_json"] or "{}"),
            row_count=int(row["row_count"]),
            sample_rows=json.loads(row["sample_rows_json"] or "[]"),
            created_at=_iso_to_dt(str(row["created_at"])),
        )

    @staticmethod
    def _bump_version_in_tx(conn: sqlite3.Connection, collection_id: str) -> int:
        conn.execute(
            "UPDATE collections SET version = version + 1 WHERE id = ?",
            (collection_id,),
        )
        row = conn.execute(
            "SELECT version FROM collections WHERE id = ?",
            (collection_id,),
        ).fetchone()
        if row is None:
            raise StorageError(
                f"Collection '{collection_id}' does not exist.",
                details={"collection_id": collection_id},
            )
        return int(row["version"])

    # ------------------------------------------------------------------
    # Collections CRUD
    # ------------------------------------------------------------------

    def create_collection(
        self,
        name: str,
        description: str = "",
        collection_id: Optional[str] = None,
    ) -> CollectionInfo:
        """Create a new knowledge base collection."""
        clean_name = name.strip()
        if not clean_name:
            raise StorageError("Collection name must not be empty.")
        cid = (collection_id.strip() if collection_id else f"col_{uuid.uuid4().hex[:12]}")
        if not cid:
            raise StorageError("Collection ID must not be empty.")
        created_at = _utc_now_iso()

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, name FROM collections WHERE id = ? OR name = ?",
                (cid, clean_name),
            ).fetchone()
            if existing is not None:
                raise StorageError(
                    f"Collection already exists (id='{existing['id']}', name='{existing['name']}').",
                    details={"collection_id": cid, "name": clean_name},
                )
            conn.execute(
                """
                INSERT INTO collections (id, name, description, version, created_at)
                VALUES (?, ?, ?, 1, ?)
                """,
                (cid, clean_name, description, created_at),
            )

        return CollectionInfo(
            id=cid,
            name=clean_name,
            description=description,
            created_at=_iso_to_dt(created_at),
            document_count=0,
            chunk_count=0,
        )

    def get_collection(self, collection_id: str) -> Optional[CollectionInfo]:
        """Retrieve collection metadata along with current document and chunk counts."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                """
                SELECT
                    c.id,
                    c.name,
                    c.description,
                    c.created_at,
                    (SELECT COUNT(*) FROM documents d WHERE d.collection_id = c.id) AS document_count,
                    (SELECT COUNT(*) FROM chunks ch WHERE ch.collection_id = c.id) AS chunk_count
                FROM collections c
                WHERE c.id = ?
                """,
                (collection_id,),
            ).fetchone()
            if row is None:
                return None
            return CollectionInfo(
                id=str(row["id"]),
                name=str(row["name"]),
                description=str(row["description"]),
                created_at=_iso_to_dt(str(row["created_at"])),
                document_count=int(row["document_count"]),
                chunk_count=int(row["chunk_count"]),
            )

    def list_collections(self) -> list[CollectionInfo]:
        """List all collections with document and chunk counts."""
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT
                    c.id,
                    c.name,
                    c.description,
                    c.created_at,
                    (SELECT COUNT(*) FROM documents d WHERE d.collection_id = c.id) AS document_count,
                    (SELECT COUNT(*) FROM chunks ch WHERE ch.collection_id = c.id) AS chunk_count
                FROM collections c
                ORDER BY c.created_at ASC, c.id ASC
                """
            ).fetchall()
            return [
                CollectionInfo(
                    id=str(row["id"]),
                    name=str(row["name"]),
                    description=str(row["description"]),
                    created_at=_iso_to_dt(str(row["created_at"])),
                    document_count=int(row["document_count"]),
                    chunk_count=int(row["chunk_count"]),
                )
                for row in rows
            ]

    def delete_collection(self, collection_id: str) -> bool:
        """Atomically delete a non-default collection, its FTS5 entries, tabular tables, and cache."""
        if collection_id == "default":
            raise StorageError(
                "The 'default' collection cannot be deleted.",
                details={"collection_id": collection_id},
            )
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM collections WHERE id = ?",
                (collection_id,),
            ).fetchone()
            if exists is None:
                return False

            tabular_rows = conn.execute(
                "SELECT table_name FROM tabular_datasets WHERE collection_id = ?",
                (collection_id,),
            ).fetchall()
            for trow in tabular_rows:
                tname = _validate_table_identifier(str(trow["table_name"]))
                conn.execute(f'DROP TABLE IF EXISTS "{tname}"')

            conn.execute(
                "DELETE FROM chunks_fts WHERE collection_id = ?",
                (collection_id,),
            )
            conn.execute(
                "DELETE FROM query_cache WHERE collection_id = ?",
                (collection_id,),
            )
            conn.execute(
                "DELETE FROM collections WHERE id = ?",
                (collection_id,),
            )
        return True

    def get_collection_version(self, collection_id: str) -> int:
        """Return the current version counter for a collection."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                "SELECT version FROM collections WHERE id = ?",
                (collection_id,),
            ).fetchone()
            if row is None:
                raise StorageError(
                    f"Collection '{collection_id}' does not exist.",
                    details={"collection_id": collection_id},
                )
            return int(row["version"])

    def bump_collection_version(self, collection_id: str) -> int:
        """Increment and return a collection's version counter."""
        with self._connect() as conn:
            return self._bump_version_in_tx(conn, collection_id)

    # ------------------------------------------------------------------
    # Documents CRUD
    # ------------------------------------------------------------------

    def upsert_document(self, doc: DocumentRecord) -> DocumentRecord:
        """Insert or update a document record and increment its collection version."""
        with self._connect() as conn:
            col_exists = conn.execute(
                "SELECT 1 FROM collections WHERE id = ?",
                (doc.collection_id,),
            ).fetchone()
            if col_exists is None:
                raise StorageError(
                    f"Collection '{doc.collection_id}' does not exist.",
                    details={"collection_id": doc.collection_id, "document_id": doc.id},
                )

            created_iso = _dt_to_iso(doc.created_at)
            updated_iso = _dt_to_iso(doc.updated_at)
            tags_json = json.dumps(doc.tags, ensure_ascii=False)
            metadata_json = json.dumps(doc.metadata, ensure_ascii=False)

            conn.execute(
                """
                INSERT INTO documents (
                    id, collection_id, source_path, filename, file_type,
                    sha256, byte_size, title, summary, tags_json,
                    metadata_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    collection_id = excluded.collection_id,
                    source_path = excluded.source_path,
                    filename = excluded.filename,
                    file_type = excluded.file_type,
                    sha256 = excluded.sha256,
                    byte_size = excluded.byte_size,
                    title = excluded.title,
                    summary = excluded.summary,
                    tags_json = excluded.tags_json,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    doc.id,
                    doc.collection_id,
                    doc.source_path,
                    doc.filename,
                    doc.file_type.value,
                    doc.sha256,
                    doc.byte_size,
                    doc.title,
                    doc.summary,
                    tags_json,
                    metadata_json,
                    created_iso,
                    updated_iso,
                ),
            )
            self._bump_version_in_tx(conn, doc.collection_id)
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (doc.id,),
            ).fetchone()
            return self._row_to_document(row)

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        """Fetch a single document by ID."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

    def find_document_by_source(
        self,
        collection_id: str,
        source_path: str,
    ) -> Optional[DocumentRecord]:
        """Find a document within a collection by its source path."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE collection_id = ? AND source_path = ?
                LIMIT 1
                """,
                (collection_id, source_path),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

    def find_document_by_sha256(
        self,
        collection_id: str,
        sha256: str,
    ) -> Optional[DocumentRecord]:
        """Find a document within a collection by its content SHA-256 hash."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                """
                SELECT * FROM documents
                WHERE collection_id = ? AND sha256 = ?
                LIMIT 1
                """,
                (collection_id, sha256),
            ).fetchone()
            return self._row_to_document(row) if row is not None else None

    def list_documents(
        self,
        collection_id: Optional[str] = None,
        file_types: Optional[list[FileType]] = None,
    ) -> list[DocumentRecord]:
        """List documents with optional collection and file-type filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if collection_id is not None:
            clauses.append("collection_id = ?")
            params.append(collection_id)
        if file_types:
            placeholders = ",".join("?" for _ in file_types)
            clauses.append(f"file_type IN ({placeholders})")
            params.extend(ft.value for ft in file_types)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM documents {where_sql} ORDER BY created_at ASC, id ASC",
                params,
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        """Atomically delete a document, its FTS5 index entries, tabular tables, and chunks."""
        with self._connect() as conn:
            doc_row = conn.execute(
                "SELECT collection_id FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if doc_row is None:
                return False
            collection_id = str(doc_row["collection_id"])

            tabular_rows = conn.execute(
                "SELECT table_name FROM tabular_datasets WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            for trow in tabular_rows:
                tname = _validate_table_identifier(str(trow["table_name"]))
                conn.execute(f'DROP TABLE IF EXISTS "{tname}"')

            conn.execute(
                """
                DELETE FROM chunks_fts
                WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)
                """,
                (document_id,),
            )
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            self._bump_version_in_tx(conn, collection_id)
        return True

    # ------------------------------------------------------------------
    # Chunks & FTS5 BM25 Search
    # ------------------------------------------------------------------

    def insert_chunks(
        self,
        chunks: list[ChunkRecord],
        embeddings: Optional[dict[str, np.ndarray]] = None,
    ) -> int:
        """Persist chunks, optional normalized BLOB embeddings, and FTS5 rows atomically."""
        if not chunks:
            return 0

        emb_map = embeddings or {}
        prepared: list[tuple[ChunkRecord, Optional[bytes], Optional[int]]] = []
        for chunk in chunks:
            blob: Optional[bytes] = None
            emb_dim: Optional[int] = None
            if chunk.id in emb_map and emb_map[chunk.id] is not None:
                blob = serialize_vector(emb_map[chunk.id])
                emb_dim = len(blob) // 4
            prepared.append((chunk, blob, emb_dim))

        affected_collections: set[str] = set()
        with self._connect() as conn:
            for chunk, blob, emb_dim in prepared:
                affected_collections.add(chunk.collection_id)
                metadata_json = json.dumps(chunk.metadata, ensure_ascii=False)
                conn.execute(
                    """
                    INSERT INTO chunks (
                        id, document_id, collection_id, parent_id, level,
                        chunk_index, content, token_count, section_path,
                        page_number, line_start, line_end, source_file,
                        file_type, metadata_json, embedding, embedding_dim
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        document_id = excluded.document_id,
                        collection_id = excluded.collection_id,
                        parent_id = excluded.parent_id,
                        level = excluded.level,
                        chunk_index = excluded.chunk_index,
                        content = excluded.content,
                        token_count = excluded.token_count,
                        section_path = excluded.section_path,
                        page_number = excluded.page_number,
                        line_start = excluded.line_start,
                        line_end = excluded.line_end,
                        source_file = excluded.source_file,
                        file_type = excluded.file_type,
                        metadata_json = excluded.metadata_json,
                        embedding = excluded.embedding,
                        embedding_dim = excluded.embedding_dim
                    """,
                    (
                        chunk.id,
                        chunk.document_id,
                        chunk.collection_id,
                        chunk.parent_id,
                        chunk.level.value,
                        chunk.chunk_index,
                        chunk.content,
                        chunk.token_count,
                        chunk.section_path,
                        chunk.page_number,
                        chunk.line_start,
                        chunk.line_end,
                        chunk.source_file,
                        chunk.file_type.value,
                        metadata_json,
                        blob,
                        emb_dim,
                    ),
                )
                conn.execute(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?",
                    (chunk.id,),
                )
                conn.execute(
                    """
                    INSERT INTO chunks_fts (
                        chunk_id, collection_id, level, source_file, section_path, content
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.id,
                        chunk.collection_id,
                        chunk.level.value,
                        chunk.source_file,
                        chunk.section_path,
                        chunk.content,
                    ),
                )

            for cid in affected_collections:
                self._bump_version_in_tx(conn, cid)

        return len(prepared)

    def get_chunk(self, chunk_id: str) -> Optional[ChunkRecord]:
        """Fetch a single chunk by ID."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                "SELECT * FROM chunks WHERE id = ?",
                (chunk_id,),
            ).fetchone()
            return self._row_to_chunk(row) if row is not None else None

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]:
        """Fetch multiple chunks by ID, preserving requested order for existing IDs."""
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE id IN ({placeholders})",
                chunk_ids,
            ).fetchall()
        by_id = {str(row["id"]): self._row_to_chunk(row) for row in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def get_chunks_by_document(
        self,
        document_id: str,
        level: Optional[ChunkLevel] = None,
    ) -> list[ChunkRecord]:
        """Fetch all chunks for a document ordered by ``chunk_index ASC``."""
        with self._connect(readonly=True) as conn:
            if level is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM chunks
                    WHERE document_id = ? AND level = ?
                    ORDER BY chunk_index ASC, id ASC
                    """,
                    (document_id, level.value),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM chunks
                    WHERE document_id = ?
                    ORDER BY chunk_index ASC, id ASC
                    """,
                    (document_id,),
                ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def get_neighbor_chunks(
        self,
        chunk: ChunkRecord,
        window: int = 1,
    ) -> list[ChunkRecord]:
        """Fetch neighboring chunks in the same document and level within ``±window``."""
        safe_window = max(0, int(window))
        low = chunk.chunk_index - safe_window
        high = chunk.chunk_index + safe_window
        with self._connect(readonly=True) as conn:
            rows = conn.execute(
                """
                SELECT * FROM chunks
                WHERE document_id = ?
                  AND level = ?
                  AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC, id ASC
                """,
                (chunk.document_id, chunk.level.value, low, high),
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    @staticmethod
    def _tags_match(doc_tags_json: str, wanted_tags_lower: set[str]) -> bool:
        try:
            doc_tags = json.loads(doc_tags_json or "[]")
        except json.JSONDecodeError:
            return False
        doc_tags_lower = {str(t).strip().lower() for t in doc_tags if str(t).strip()}
        return bool(doc_tags_lower & wanted_tags_lower)

    def search_fts(
        self,
        query: str,
        filters: Optional[SearchFilter] = None,
        level: ChunkLevel = ChunkLevel.CHILD,
        top_k: int = 15,
    ) -> list[tuple[ChunkRecord, float]]:
        """Run BM25 full-text search via FTS5 with safe tokenization and filters."""
        if top_k <= 0:
            return []
        fts_query = _build_safe_fts_query(query)
        if not fts_query:
            return []

        clauses: list[str] = ["chunks_fts MATCH ?", "c.level = ?"]
        params: list[Any] = [fts_query, level.value]

        wanted_tags_lower: Optional[set[str]] = None
        if filters is not None:
            if filters.collection_id:
                clauses.append("c.collection_id = ?")
                params.append(filters.collection_id)
            if filters.file_types:
                placeholders = ",".join("?" for _ in filters.file_types)
                clauses.append(f"c.file_type IN ({placeholders})")
                params.extend(ft.value for ft in filters.file_types)
            if filters.source_files:
                placeholders = ",".join("?" for _ in filters.source_files)
                clauses.append(f"c.source_file IN ({placeholders})")
                params.extend(filters.source_files)
            if filters.tags:
                wanted_tags_lower = {
                    t.strip().lower() for t in filters.tags if t.strip()
                }

        limit_sql = "" if wanted_tags_lower else "LIMIT ?"
        if not wanted_tags_lower:
            params.append(int(top_k))

        sql = f"""
            SELECT c.*, d.tags_json AS doc_tags_json, bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.chunk_id
            JOIN documents d ON d.id = c.document_id
            WHERE {' AND '.join(clauses)}
            ORDER BY raw_bm25 ASC
            {limit_sql}
        """

        with self._connect(readonly=True) as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[tuple[ChunkRecord, float]] = []
        for row in rows:
            if wanted_tags_lower and not self._tags_match(
                str(row["doc_tags_json"]), wanted_tags_lower
            ):
                continue
            raw_bm25 = float(row["raw_bm25"])
            score = max(0.0, -raw_bm25) if raw_bm25 <= 0.0 else abs(raw_bm25)
            results.append((self._row_to_chunk(row), score))

        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]

    def get_chunks_with_embeddings(
        self,
        filters: Optional[SearchFilter] = None,
        level: ChunkLevel = ChunkLevel.CHILD,
    ) -> list[tuple[ChunkRecord, bytes, int]]:
        """Fetch chunks that have stored BLOB embeddings matching optional filters."""
        clauses: list[str] = [
            "c.level = ?",
            "c.embedding IS NOT NULL",
            "c.embedding_dim IS NOT NULL",
        ]
        params: list[Any] = [level.value]

        wanted_tags_lower: Optional[set[str]] = None
        if filters is not None:
            if filters.collection_id:
                clauses.append("c.collection_id = ?")
                params.append(filters.collection_id)
            if filters.file_types:
                placeholders = ",".join("?" for _ in filters.file_types)
                clauses.append(f"c.file_type IN ({placeholders})")
                params.extend(ft.value for ft in filters.file_types)
            if filters.source_files:
                placeholders = ",".join("?" for _ in filters.source_files)
                clauses.append(f"c.source_file IN ({placeholders})")
                params.extend(filters.source_files)
            if filters.tags:
                wanted_tags_lower = {
                    t.strip().lower() for t in filters.tags if t.strip()
                }

        sql = f"""
            SELECT c.*, d.tags_json AS doc_tags_json
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE {' AND '.join(clauses)}
            ORDER BY c.id ASC
        """

        with self._connect(readonly=True) as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[tuple[ChunkRecord, bytes, int]] = []
        for row in rows:
            if wanted_tags_lower and not self._tags_match(
                str(row["doc_tags_json"]), wanted_tags_lower
            ):
                continue
            blob = bytes(row["embedding"])
            emb_dim = int(row["embedding_dim"])
            results.append((self._row_to_chunk(row), blob, emb_dim))
        return results

    # ------------------------------------------------------------------
    # Tabular Datasets & Read-Only SQL Execution
    # ------------------------------------------------------------------

    def register_tabular_dataset(
        self,
        record: TabularDatasetRecord,
        rows: list[dict[str, Any]],
    ) -> TabularDatasetRecord:
        """Create a physical SQLite table, load rows safely, and register schema metadata."""
        table_name = _validate_table_identifier(record.table_name)
        if not record.columns:
            raise StorageError(
                "Tabular dataset must define at least one column.",
                details={"table_name": table_name},
            )

        seen_cols: set[str] = set()
        col_mapping: list[tuple[str, str]] = []
        normalized_columns: list[str] = []
        normalized_types: dict[str, str] = {}

        for idx, orig_col in enumerate(record.columns):
            safe_col = _normalize_column_identifier(orig_col, seen_cols, idx)
            col_mapping.append((orig_col, safe_col))
            normalized_columns.append(safe_col)
            hint = record.column_types.get(orig_col) or record.column_types.get(safe_col) or "TEXT"
            normalized_types[safe_col] = hint

        col_defs = ", ".join(
            f'"{safe_col}" {_sqlite_column_type(normalized_types[safe_col])}'
            for safe_col in normalized_columns
        )
        quoted_cols = ", ".join(f'"{c}"' for c in normalized_columns)
        placeholders = ", ".join("?" for _ in normalized_columns)

        insert_tuples: list[tuple[Any, ...]] = []
        normalized_sample_rows: list[dict[str, Any]] = []
        for row_dict in rows:
            values = tuple(row_dict.get(orig, row_dict.get(safe)) for orig, safe in col_mapping)
            insert_tuples.append(values)
            if len(normalized_sample_rows) < 5:
                normalized_sample_rows.append(
                    {safe: row_dict.get(orig, row_dict.get(safe)) for orig, safe in col_mapping}
                )

        sample_rows = record.sample_rows if record.sample_rows else normalized_sample_rows
        row_count = len(rows)
        created_iso = _dt_to_iso(record.created_at)

        with self._connect() as conn:
            doc_exists = conn.execute(
                "SELECT 1 FROM documents WHERE id = ?",
                (record.document_id,),
            ).fetchone()
            if doc_exists is None:
                raise StorageError(
                    f"Document '{record.document_id}' does not exist.",
                    details={"document_id": record.document_id, "table_name": table_name},
                )

            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
            conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')
            if insert_tuples:
                conn.executemany(
                    f'INSERT INTO "{table_name}" ({quoted_cols}) VALUES ({placeholders})',
                    insert_tuples,
                )

            conn.execute(
                """
                INSERT INTO tabular_datasets (
                    id, document_id, collection_id, table_name, source_file,
                    sheet_name, columns_json, column_types_json, row_count,
                    sample_rows_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(table_name) DO UPDATE SET
                    id = excluded.id,
                    document_id = excluded.document_id,
                    collection_id = excluded.collection_id,
                    source_file = excluded.source_file,
                    sheet_name = excluded.sheet_name,
                    columns_json = excluded.columns_json,
                    column_types_json = excluded.column_types_json,
                    row_count = excluded.row_count,
                    sample_rows_json = excluded.sample_rows_json,
                    created_at = excluded.created_at
                """,
                (
                    record.id,
                    record.document_id,
                    record.collection_id,
                    table_name,
                    record.source_file,
                    record.sheet_name,
                    json.dumps(normalized_columns, ensure_ascii=False),
                    json.dumps(normalized_types, ensure_ascii=False),
                    row_count,
                    json.dumps(sample_rows, ensure_ascii=False, default=str),
                    created_iso,
                ),
            )
            self._bump_version_in_tx(conn, record.collection_id)
            saved = conn.execute(
                "SELECT * FROM tabular_datasets WHERE table_name = ?",
                (table_name,),
            ).fetchone()
            return self._row_to_tabular(saved)

    def list_tabular_datasets(
        self,
        collection_id: Optional[str] = None,
    ) -> list[TabularDatasetRecord]:
        """List registered tabular datasets, optionally filtered by collection."""
        with self._connect(readonly=True) as conn:
            if collection_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM tabular_datasets
                    WHERE collection_id = ?
                    ORDER BY created_at ASC, table_name ASC
                    """,
                    (collection_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tabular_datasets ORDER BY created_at ASC, table_name ASC"
                ).fetchall()
        return [self._row_to_tabular(row) for row in rows]

    def get_tabular_dataset(self, table_name: str) -> Optional[TabularDatasetRecord]:
        """Fetch tabular dataset metadata by physical table name."""
        with self._connect(readonly=True) as conn:
            row = conn.execute(
                "SELECT * FROM tabular_datasets WHERE table_name = ?",
                (table_name,),
            ).fetchone()
            return self._row_to_tabular(row) if row is not None else None

    def execute_readonly_sql(
        self,
        sql: str,
        max_rows: int = 200,
    ) -> list[dict[str, Any]]:
        """Execute a strictly validated single read-only SELECT/WITH query."""
        if not isinstance(sql, str) or not sql.strip():
            raise StorageError("SQL query must not be empty.")
        if max_rows <= 0:
            return []

        cleaned = sql.strip()
        if cleaned.endswith(";"):
            cleaned = cleaned[:-1].strip()
        if not cleaned:
            raise StorageError("SQL query must not be empty.")

        unquoted = _strip_sql_string_literals(cleaned)

        if "--" in unquoted or "/*" in unquoted or "*/" in unquoted:
            raise StorageError(
                "SQL comments are not allowed in read-only queries.",
                details={"sql": sql},
            )
        if ";" in unquoted:
            raise StorageError(
                "Multiple SQL statements are not permitted.",
                details={"sql": sql},
            )
        if not _READONLY_START_RE.match(unquoted):
            raise StorageError(
                "Only SELECT or WITH ... SELECT queries are permitted.",
                details={"sql": sql},
            )
        if re.match(r"^\s*WITH\b", unquoted, flags=re.IGNORECASE) and not re.search(
            r"\bSELECT\b", unquoted, flags=re.IGNORECASE
        ):
            raise StorageError(
                "WITH queries must contain a SELECT statement.",
                details={"sql": sql},
            )

        forbidden = _FORBIDDEN_SQL_RE.search(unquoted)
        if forbidden is not None:
            raise StorageError(
                f"Forbidden SQL keyword '{forbidden.group(1).upper()}' in read-only query.",
                details={"keyword": forbidden.group(1).upper(), "sql": sql},
            )

        with self._connect(readonly=True) as conn:
            cursor = conn.execute(cleaned)
            rows = cursor.fetchmany(int(max_rows))
            return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Stats & Health Checks
    # ------------------------------------------------------------------

    def get_stats(self, collection_id: Optional[str] = None) -> dict[str, Any]:
        """Return aggregate counts across collections, documents, chunks, tables, and chats."""
        with self._connect(readonly=True) as conn:
            if collection_id is not None:
                col_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM collections WHERE id = ?",
                        (collection_id,),
                    ).fetchone()[0]
                )
                doc_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM documents WHERE collection_id = ?",
                        (collection_id,),
                    ).fetchone()[0]
                )
                parent_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE collection_id = ? AND level = 'parent'",
                        (collection_id,),
                    ).fetchone()[0]
                )
                child_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE collection_id = ? AND level = 'child'",
                        (collection_id,),
                    ).fetchone()[0]
                )
                tabular_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM tabular_datasets WHERE collection_id = ?",
                        (collection_id,),
                    ).fetchone()[0]
                )
                session_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chat_sessions WHERE collection_id = ?",
                        (collection_id,),
                    ).fetchone()[0]
                )
                message_count = int(
                    conn.execute(
                        """
                        SELECT COUNT(*) FROM chat_messages m
                        JOIN chat_sessions s ON s.id = m.session_id
                        WHERE s.collection_id = ?
                        """,
                        (collection_id,),
                    ).fetchone()[0]
                )
                ft_rows = conn.execute(
                    """
                    SELECT file_type, COUNT(*) AS cnt
                    FROM documents
                    WHERE collection_id = ?
                    GROUP BY file_type
                    """,
                    (collection_id,),
                ).fetchall()
            else:
                col_count = int(conn.execute("SELECT COUNT(*) FROM collections").fetchone()[0])
                doc_count = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
                parent_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE level = 'parent'"
                    ).fetchone()[0]
                )
                child_count = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM chunks WHERE level = 'child'"
                    ).fetchone()[0]
                )
                tabular_count = int(
                    conn.execute("SELECT COUNT(*) FROM tabular_datasets").fetchone()[0]
                )
                session_count = int(
                    conn.execute("SELECT COUNT(*) FROM chat_sessions").fetchone()[0]
                )
                message_count = int(
                    conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
                )
                ft_rows = conn.execute(
                    "SELECT file_type, COUNT(*) AS cnt FROM documents GROUP BY file_type"
                ).fetchall()

        return {
            "collections": col_count,
            "documents": doc_count,
            "parent_chunks": parent_count,
            "child_chunks": child_count,
            "tabular_datasets": tabular_count,
            "chat_sessions": session_count,
            "chat_messages": message_count,
            "file_type_counts": {str(r["file_type"]): int(r["cnt"]) for r in ft_rows},
        }

    def check_integrity(self) -> dict[str, Any]:
        """Verify SQLite WAL mode, integrity_check, and FTS5 availability."""
        with self._connect(readonly=True) as conn:
            journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
            integrity_ok = str(integrity_row[0]).lower() == "ok" if integrity_row else False

            fts5_enabled = False
            try:
                conn.execute("SELECT count(*) FROM chunks_fts").fetchone()
                fts5_enabled = True
            except sqlite3.Error:
                fts5_enabled = False

        return {
            "wal_mode": journal_mode == "wal",
            "sqlite_version": sqlite3.sqlite_version,
            "fts5_enabled": fts5_enabled,
            "ok": bool(integrity_ok and fts5_enabled),
        }


__all__ = ["DatabaseManager"]
