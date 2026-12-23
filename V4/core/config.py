"""Hierarchical configuration system for Microsoft Foundry Local RAG V4.0."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings.sources import EnvSettingsSource

from V4.core.exceptions import ConfigurationError

_VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)


class ModelsConfig(BaseModel):
    """Configuration for Foundry Local model loading and generation."""

    app_name: str = "foundry-local-rag-v4"
    llm_alias: str = "phi-4-mini"
    embedding_alias: str = "qwen3-embedding-0.6b"
    embedding_dim: int = Field(default=1024, ge=16, le=4096)
    mock_mode: bool = False
    low_memory_mode: bool = True
    idle_unload_seconds: int = Field(default=300, ge=0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=32)
    web_service_url: str = "http://127.0.0.1:0"


class StorageConfig(BaseModel):
    """Configuration for SQLite persistence and query caching."""

    db_path: str = "V4/data/knowledge_base_v4.db"
    default_collection: str = "default"
    cache_ttl_seconds: int = Field(default=3600, ge=0)
    cache_max_entries: int = Field(default=500, ge=1)
    wal_mode: bool = True


class IngestionConfig(BaseModel):
    """Configuration for document ingestion, chunking, and web safety limits."""

    docs_dir: str = "documents"
    parent_chunk_chars: int = Field(default=1600, ge=200)
    child_chunk_chars: int = Field(default=400, ge=50)
    child_chunk_overlap: int = Field(default=60, ge=0)
    enable_llm_summary: bool = True
    enable_contextual_enrichment: bool = False
    max_file_size_mb: int = Field(default=25, ge=1)
    web_timeout_seconds: int = Field(default=10, ge=1)
    web_max_bytes: int = Field(default=2_000_000, ge=1024)
    web_allow_private_ips: bool = False

    @model_validator(mode="after")
    def _validate_chunk_geometry(self) -> IngestionConfig:
        """Ensure overlap < child chunk size <= parent chunk size."""
        if self.child_chunk_overlap >= self.child_chunk_chars:
            raise ValueError(
                "child_chunk_overlap must be strictly less than child_chunk_chars "
                f"(got overlap={self.child_chunk_overlap}, child={self.child_chunk_chars})."
            )
        if self.child_chunk_chars > self.parent_chunk_chars:
            raise ValueError(
                "child_chunk_chars must be less than or equal to parent_chunk_chars "
                f"(got child={self.child_chunk_chars}, parent={self.parent_chunk_chars})."
            )
        return self


class RetrievalConfig(BaseModel):
    """Configuration for hybrid retrieval, fusion, reranking, and CRAG."""

    vector_top_k: int = Field(default=15, ge=1)
    bm25_top_k: int = Field(default=15, ge=1)
    final_top_k: int = Field(default=4, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    vector_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    bm25_weight: float = Field(default=0.4, ge=0.0, le=1.0)
    neighbor_window: int = Field(default=1, ge=0)
    max_context_tokens: int = Field(default=3000, ge=256)
    use_multi_query: bool = True
    use_hyde: bool = False
    use_reranker: bool = True
    use_crag: bool = True
    max_crag_retries: int = Field(default=1, ge=0, le=3)
    min_similarity_threshold: float = Field(default=0.15, ge=0.0, le=1.0)


class ApiConfig(BaseModel):
    """Configuration for the FastAPI backend server."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    api_key: str = "dev-local-key"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8501", "http://127.0.0.1:8501"]
    )


class LoggingConfig(BaseModel):
    """Configuration for centralized V4 logging."""

    level: str = "INFO"
    json_format: bool = False
    log_file: Optional[str] = None

    @field_validator("level")
    @classmethod
    def _validate_level(cls, value: str) -> str:
        """Normalize and validate the logging level name."""
        normalized = value.strip().upper()
        if normalized not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid logging level '{value}'. Expected one of {sorted(_VALID_LOG_LEVELS)}."
            )
        return normalized


class AppConfig(BaseSettings):
    """Root application configuration combining all V4 subsystems."""

    model_config = SettingsConfigDict(
        env_prefix="FOUNDRY_RAG_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    version: str = "4.0.0"
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def deep_merge(base: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``incoming`` into a deep copy of ``base``.

    Nested mappings are merged key-by-key so overriding a single nested key
    never drops sibling keys.
    """
    result: dict[str, Any] = deepcopy(base)
    for key, value in incoming.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _default_config_dict() -> dict[str, Any]:
    """Build the baseline dictionary from Pydantic sub-model defaults."""
    return {
        "version": "4.0.0",
        "models": ModelsConfig().model_dump(),
        "storage": StorageConfig().model_dump(),
        "ingestion": IngestionConfig().model_dump(),
        "retrieval": RetrievalConfig().model_dump(),
        "api": ApiConfig().model_dump(),
        "logging": LoggingConfig().model_dump(),
    }


def _load_yaml_dict(yaml_path: Union[str, Path]) -> dict[str, Any]:
    """Read and parse a YAML file into a dictionary."""
    path = Path(yaml_path)
    if not path.is_file():
        raise ConfigurationError(
            f"Configuration YAML file not found: {path}",
            details={"yaml_path": str(path)},
        )
    try:
        raw_text = path.read_text(encoding="utf-8")
        parsed = yaml.safe_load(raw_text)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(
            f"Failed to parse YAML configuration file: {path}",
            details={"yaml_path": str(path), "error": str(exc)},
        ) from exc

    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ConfigurationError(
            "YAML configuration root must be a mapping (dictionary).",
            details={"yaml_path": str(path), "actual_type": type(parsed).__name__},
        )
    return parsed


def load_config(
    yaml_path: Optional[Union[str, Path]] = None,
    overrides: Optional[dict[str, Any]] = None,
) -> AppConfig:
    """Load hierarchical configuration with strict precedence.

    Precedence (lowest to highest):
        1. Model defaults
        2. YAML configuration file (if ``yaml_path`` is provided)
        3. ``FOUNDRY_RAG_*`` environment variables (nested via ``__``)
        4. Explicit ``overrides`` dictionary

    Args:
        yaml_path: Optional path to a YAML configuration file.
        overrides: Optional nested dictionary overriding all lower layers.

    Returns:
        Validated ``AppConfig`` instance.

    Raises:
        ConfigurationError: If YAML loading, env parsing, or validation fails.
    """
    merged = _default_config_dict()

    if yaml_path is not None:
        yaml_data = _load_yaml_dict(yaml_path)
        merged = deep_merge(merged, yaml_data)

    try:
        env_source = EnvSettingsSource(AppConfig)
        env_data = env_source()
        if env_data:
            merged = deep_merge(merged, env_data)
    except Exception as exc:
        raise ConfigurationError(
            f"Failed to parse FOUNDRY_RAG_* environment variables: {exc}",
            details={"error_type": type(exc).__name__},
        ) from exc

    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ConfigurationError(
                "Configuration overrides must be a dictionary.",
                details={"actual_type": type(overrides).__name__},
            )
        merged = deep_merge(merged, overrides)

    try:
        return AppConfig.model_validate(merged)
    except (ValidationError, ValueError, TypeError) as exc:
        raise ConfigurationError(
            f"Invalid V4 configuration: {exc}",
            details={"error_type": type(exc).__name__},
        ) from exc


__all__ = [
    "ModelsConfig",
    "StorageConfig",
    "IngestionConfig",
    "RetrievalConfig",
    "ApiConfig",
    "LoggingConfig",
    "AppConfig",
    "deep_merge",
    "load_config",
]
