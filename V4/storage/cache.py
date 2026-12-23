"""Collection-version-aware, TTL & LRU persistent query cache backed by SQLite."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Optional

from pydantic import ValidationError

from V4.core.exceptions import StorageError
from V4.core.logging_utils import get_logger
from V4.core.schemas import QueryResponse, SearchFilter
from V4.storage.database import DatabaseManager

logger = get_logger(__name__)


class QueryCache:
    """Persistent SQLite query response cache with TTL, LRU eviction, and version invalidation."""

    def __init__(
        self,
        db: DatabaseManager,
        ttl_seconds: int = 3600,
        max_entries: int = 500,
    ) -> None:
        self.db: DatabaseManager = db
        self.ttl_seconds: int = int(ttl_seconds)
        self.max_entries: int = max(1, int(max_entries))

    @staticmethod
    def make_key(
        query: str,
        collection_id: str = "default",
        filters: Optional[SearchFilter] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> str:
        """Compute a deterministic SHA-256 cache key from normalized query and parameters."""
        normalized_query = " ".join(query.strip().lower().split())
        filter_payload: Optional[dict[str, Any]] = None
        if filters is not None:
            filter_payload = {
                "collection_id": filters.collection_id,
                "file_types": (
                    sorted(ft.value for ft in filters.file_types)
                    if filters.file_types
                    else None
                ),
                "source_files": (
                    sorted(filters.source_files)
                    if filters.source_files
                    else None
                ),
                "tags": (
                    sorted(t.strip().lower() for t in filters.tags if t.strip())
                    if filters.tags
                    else None
                ),
            }

        payload: dict[str, Any] = {
            "query": normalized_query,
            "collection_id": collection_id,
            "filters": filter_payload,
            "extra": extra if extra is not None else None,
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(
        self,
        cache_key: str,
        collection_id: str = "default",
        now: Optional[float] = None,
    ) -> Optional[QueryResponse]:
        """Retrieve a valid cached ``QueryResponse`` or return ``None`` on miss/expiry/stale version."""
        if self.ttl_seconds <= 0:
            return None

        current = time.time() if now is None else float(now)
        try:
            current_version = self.db.get_collection_version(collection_id)
        except StorageError:
            return None

        with self.db._connect() as conn:
            row = conn.execute(
                """
                SELECT cache_key, collection_id, collection_version, response_json, expires_at
                FROM query_cache
                WHERE cache_key = ? AND collection_id = ?
                """,
                (cache_key, collection_id),
            ).fetchone()
            if row is None:
                return None

            expires_at = float(row["expires_at"])
            cached_version = int(row["collection_version"])
            if expires_at <= current or cached_version != current_version:
                conn.execute(
                    "DELETE FROM query_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                return None

            try:
                response = QueryResponse.model_validate_json(str(row["response_json"]))
            except (ValidationError, ValueError) as exc:
                logger.warning(
                    "Deleting corrupted cache entry '%s': %s", cache_key, exc
                )
                conn.execute(
                    "DELETE FROM query_cache WHERE cache_key = ?",
                    (cache_key,),
                )
                return None

            conn.execute(
                "UPDATE query_cache SET last_accessed_at = ? WHERE cache_key = ?",
                (current, cache_key),
            )
            return response

    def set(
        self,
        cache_key: str,
        collection_id: str,
        query_text: str,
        response: QueryResponse,
        now: Optional[float] = None,
    ) -> None:
        """Persist a ``QueryResponse`` in the cache and enforce LRU ``max_entries``."""
        if self.ttl_seconds <= 0:
            return

        current = time.time() if now is None else float(now)
        expires_at = current + float(self.ttl_seconds)
        version = self.db.get_collection_version(collection_id)
        response_json = response.model_dump_json()

        with self.db._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO query_cache (
                    cache_key, collection_id, collection_version, query_text,
                    response_json, created_at, expires_at, last_accessed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    collection_id,
                    version,
                    query_text,
                    response_json,
                    current,
                    expires_at,
                    current,
                ),
            )

            total_count = int(
                conn.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
            )
            overflow = total_count - self.max_entries
            if overflow > 0:
                conn.execute(
                    """
                    DELETE FROM query_cache
                    WHERE cache_key IN (
                        SELECT cache_key FROM query_cache
                        ORDER BY last_accessed_at ASC, created_at ASC
                        LIMIT ?
                    )
                    """,
                    (overflow,),
                )

    def invalidate_collection(self, collection_id: str) -> int:
        """Delete all cache entries belonging to ``collection_id``."""
        with self.db._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM query_cache WHERE collection_id = ?",
                (collection_id,),
            )
            return int(cursor.rowcount)

    def prune_expired(self, now: Optional[float] = None) -> int:
        """Delete all cache entries whose ``expires_at`` is at or before ``now``."""
        current = time.time() if now is None else float(now)
        with self.db._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM query_cache WHERE expires_at <= ?",
                (current,),
            )
            return int(cursor.rowcount)

    def clear(self) -> int:
        """Remove all entries from the query cache."""
        with self.db._connect() as conn:
            cursor = conn.execute("DELETE FROM query_cache")
            return int(cursor.rowcount)


__all__ = ["QueryCache"]
