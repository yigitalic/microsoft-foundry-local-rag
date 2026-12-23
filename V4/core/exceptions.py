"""Custom exception hierarchy for Microsoft Foundry Local RAG V4.0."""

from __future__ import annotations

from typing import Any, Optional


class FoundryRAGError(Exception):
    """Base exception for all Foundry Local RAG V4 errors.

    Args:
        message: Human-readable error description.
        details: Optional structured metadata providing error context.
    """

    def __init__(
        self,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        self.details: dict[str, Any] = dict(details) if details is not None else {}

    def to_dict(self) -> dict[str, Any]:
        """Serialize the exception into a structured dictionary."""
        return {
            "error_type": type(self).__name__,
            "message": self.message,
            "details": dict(self.details),
        }

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | details={self.details}"
        return self.message


class ConfigurationError(FoundryRAGError):
    """Raised when configuration loading or validation fails."""


class ModelError(FoundryRAGError):
    """Base exception for model lifecycle and inference failures."""


class ModelLoadError(ModelError):
    """Raised when a model fails to download, initialize, load, or unload."""


class InferenceError(ModelError):
    """Raised when LLM chat or streaming generation fails."""


class EmbeddingError(ModelError):
    """Raised when embedding generation fails or receives invalid input."""


class StorageError(FoundryRAGError):
    """Raised for database persistence and query errors."""


class MigrationError(StorageError):
    """Raised when migrating legacy databases to V4 schema fails."""


class IngestionError(FoundryRAGError):
    """Raised when parsing, chunking, or ingesting a document fails."""


class SecurityError(IngestionError):
    """Raised when ingestion violates security constraints (e.g., SSRF, size limit)."""


class RetrievalError(FoundryRAGError):
    """Raised when hybrid retrieval, fusion, or reranking fails."""


class AgentError(FoundryRAGError):
    """Raised when agent routing, synthesis, or CRAG orchestration fails."""


class TabularQueryError(AgentError):
    """Raised when generating or executing tabular SQL queries fails."""


__all__ = [
    "FoundryRAGError",
    "ConfigurationError",
    "ModelError",
    "ModelLoadError",
    "InferenceError",
    "EmbeddingError",
    "StorageError",
    "MigrationError",
    "IngestionError",
    "SecurityError",
    "RetrievalError",
    "AgentError",
    "TabularQueryError",
]
