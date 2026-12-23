"""Shared pytest fixtures reusable across all V4.0 test phases."""

from __future__ import annotations

from pathlib import Path

import pytest

from V4.core.config import AppConfig, LoggingConfig, ModelsConfig, StorageConfig
from V4.core.model_manager import FoundryModelManager


@pytest.fixture
def mock_config(tmp_path: Path) -> AppConfig:
    """Return an isolated offline ``AppConfig`` configured for mock execution."""
    return AppConfig(
        models=ModelsConfig(
            mock_mode=True,
            low_memory_mode=True,
            embedding_dim=128,
            idle_unload_seconds=60,
        ),
        storage=StorageConfig(
            db_path=str(tmp_path / "test_kb_v4.db"),
        ),
        logging=LoggingConfig(
            level="DEBUG",
            json_format=False,
            log_file=None,
        ),
    )


@pytest.fixture
def mock_model_manager(mock_config: AppConfig) -> FoundryModelManager:
    """Return a fresh ``FoundryModelManager`` in deterministic mock mode."""
    manager = FoundryModelManager(config=mock_config.models, mock=True)
    yield manager
    manager.unload_all()
