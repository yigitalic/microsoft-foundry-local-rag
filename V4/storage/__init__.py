"""Public API surface for the V4.0 storage layer."""

from V4.storage.cache import QueryCache
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore
from V4.storage.migrator import LegacyV3Migrator, migrate_v3_to_v4
from V4.storage.vector_index import VectorIndex, deserialize_vector, serialize_vector

__all__ = [
    "DatabaseManager",
    "VectorIndex",
    "serialize_vector",
    "deserialize_vector",
    "QueryCache",
    "ChatMemoryStore",
    "LegacyV3Migrator",
    "migrate_v3_to_v4",
]
