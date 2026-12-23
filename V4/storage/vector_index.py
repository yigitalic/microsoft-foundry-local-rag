"""NumPy float32 L2-normalized BLOB vector index and cosine similarity engine."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import numpy as np

from V4.core.exceptions import StorageError
from V4.core.logging_utils import get_logger
from V4.core.schemas import ChunkLevel, ChunkRecord, SearchFilter

if TYPE_CHECKING:
    from V4.storage.database import DatabaseManager

logger = get_logger(__name__)

_NORM_EPS: float = 1e-12


def _validate_and_normalize(vector: np.ndarray, label: str = "vector") -> np.ndarray:
    """Validate a 1D finite float32 vector and L2-normalize it safely."""
    try:
        arr = np.asarray(vector, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise StorageError(
            f"Invalid {label}: cannot convert to float32 numpy array.",
            details={"error": str(exc)},
        ) from exc

    if arr.ndim != 1:
        raise StorageError(
            f"Invalid {label}: expected a 1D vector, got ndim={arr.ndim}.",
            details={"shape": list(arr.shape)},
        )
    if arr.size == 0:
        raise StorageError(f"Invalid {label}: vector must not be empty.")
    if not bool(np.all(np.isfinite(arr))):
        raise StorageError(
            f"Invalid {label}: vector contains NaN or infinite values.",
            details={"dim": int(arr.shape[0])},
        )

    norm = float(np.linalg.norm(arr))
    if norm > _NORM_EPS:
        arr = (arr / np.float32(norm)).astype(np.float32, copy=False)
    return np.ascontiguousarray(arr, dtype=np.float32)


def serialize_vector(vector: np.ndarray) -> bytes:
    """Validate, L2-normalize, and serialize a 1D float32 vector to raw bytes.

    Args:
        vector: 1D numeric array representing an embedding vector.

    Returns:
        Contiguous little-endian ``float32`` byte buffer.

    Raises:
        StorageError: If ``vector`` is not 1D, empty, or contains NaN/Inf.
    """
    normalized = _validate_and_normalize(vector, label="embedding vector")
    return normalized.tobytes()


def deserialize_vector(
    blob: bytes,
    expected_dim: Optional[int] = None,
) -> np.ndarray:
    """Deserialize raw ``float32`` bytes back into a 1D NumPy array.

    Args:
        blob: Raw bytes stored in SQLite BLOB column.
        expected_dim: Optional expected vector dimensionality.

    Returns:
        Writable 1D ``np.float32`` copy of the vector.

    Raises:
        StorageError: If ``blob`` is invalid, misaligned, has mismatched
            dimensions, or contains non-finite values.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise StorageError(
            "Invalid vector BLOB: expected bytes-like object.",
            details={"actual_type": type(blob).__name__},
        )

    raw = bytes(blob)
    if len(raw) == 0 or (len(raw) % 4) != 0:
        raise StorageError(
            "Invalid vector BLOB: byte length must be a positive multiple of 4.",
            details={"byte_length": len(raw)},
        )

    arr = np.frombuffer(raw, dtype=np.float32).copy()
    if expected_dim is not None and arr.shape[0] != expected_dim:
        raise StorageError(
            f"Vector dimension mismatch: expected {expected_dim}, got {arr.shape[0]}.",
            details={"expected_dim": expected_dim, "actual_dim": int(arr.shape[0])},
        )
    if not bool(np.all(np.isfinite(arr))):
        raise StorageError(
            "Deserialized vector contains NaN or infinite values.",
            details={"dim": int(arr.shape[0])},
        )
    return arr


class VectorIndex:
    """In-process NumPy cosine similarity index backed by SQLite BLOB embeddings."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db: DatabaseManager = db

    def search(
        self,
        query_vector: np.ndarray,
        filters: Optional[SearchFilter] = None,
        top_k: int = 15,
        min_score: float = 0.0,
        level: ChunkLevel = ChunkLevel.CHILD,
    ) -> list[tuple[ChunkRecord, float]]:
        """Search indexed chunk embeddings by cosine similarity.

        Args:
            query_vector: 1D query embedding vector.
            filters: Optional retrieval filter constraints.
            top_k: Maximum number of results to return.
            min_score: Minimum cosine similarity threshold.
            level: Target chunk hierarchy level (defaults to ``ChunkLevel.CHILD``).

        Returns:
            List of ``(ChunkRecord, score)`` tuples sorted by descending similarity.

        Raises:
            StorageError: If ``query_vector`` is invalid or database lookup fails.
        """
        q_norm = _validate_and_normalize(query_vector, label="query vector")
        if top_k <= 0:
            return []

        expected_dim = int(q_norm.shape[0])
        candidates = self.db.get_chunks_with_embeddings(filters=filters, level=level)
        if not candidates:
            return []

        valid_chunks: list[ChunkRecord] = []
        valid_vectors: list[np.ndarray] = []

        for chunk, blob, emb_dim in candidates:
            if emb_dim != expected_dim:
                logger.warning(
                    "Skipping chunk '%s' due to embedding dimension mismatch "
                    "(chunk_dim=%d, query_dim=%d).",
                    chunk.id,
                    emb_dim,
                    expected_dim,
                )
                continue
            try:
                vec = deserialize_vector(blob, expected_dim=expected_dim)
            except StorageError as exc:
                logger.warning(
                    "Skipping chunk '%s' due to corrupted embedding BLOB: %s",
                    chunk.id,
                    exc.message,
                )
                continue
            valid_chunks.append(chunk)
            valid_vectors.append(vec)

        if not valid_vectors:
            return []

        matrix = np.vstack(valid_vectors).astype(np.float32, copy=False)
        scores = matrix @ q_norm

        scored: list[tuple[ChunkRecord, float]] = []
        for chunk, raw_score in zip(valid_chunks, scores.tolist()):
            score = float(raw_score)
            if score >= min_score:
                scored.append((chunk, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


__all__ = [
    "serialize_vector",
    "deserialize_vector",
    "VectorIndex",
]
