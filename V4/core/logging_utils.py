"""Centralized logging, stage timing, and hardware telemetry utilities."""

from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Optional

from V4.core.config import LoggingConfig
from V4.core.schemas import HardwareStatus, StageMetric

_ROOT_LOGGER_NAME = "V4"
_TEXT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class JsonLogFormatter(logging.Formatter):
    """Structured JSON line formatter for centralized V4 logging."""

    def format(self, record: logging.LogRecord) -> str:
        """Render a log record as a UTF-8 JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(config: Optional[LoggingConfig] = None) -> logging.Logger:
    """Configure the root ``V4`` logger idempotently.

    Calling this function multiple times replaces existing handlers cleanly
    without duplicating log lines.

    Args:
        config: Optional logging configuration; defaults to ``LoggingConfig()``.

    Returns:
        Configured ``V4`` root logger instance.
    """
    cfg = config or LoggingConfig()
    logger = logging.getLogger(_ROOT_LOGGER_NAME)
    level = getattr(logging, cfg.level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    # Close and remove previously attached handlers for idempotency.
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
        try:
            existing.close()
        except OSError:
            pass

    formatter: logging.Formatter = (
        JsonLogFormatter() if cfg.json_format else logging.Formatter(_TEXT_FORMAT)
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if cfg.log_file:
        log_path = Path(cfg.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger nested under the ``V4`` hierarchy.

    Args:
        name: Module or component logger name.

    Returns:
        A ``logging.Logger`` instance under ``V4``.
    """
    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


class StageTimer:
    """Context manager measuring execution duration of a pipeline stage.

    Records ``status="error"`` and exception metadata when the body raises,
    without suppressing the exception.
    """

    def __init__(
        self,
        stage: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.stage: str = stage
        self.metadata: dict[str, Any] = dict(metadata) if metadata is not None else {}
        self.duration_ms: float = 0.0
        self.status: str = "ok"
        self._start: float = 0.0

    def __enter__(self) -> StageTimer:
        self._start = time.perf_counter()
        self.status = "ok"
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        elapsed = (time.perf_counter() - self._start) * 1000.0
        self.duration_ms = round(max(elapsed, 0.0), 3)
        if exc_type is not None:
            self.status = "error"
            self.metadata["error_type"] = exc_type.__name__
            self.metadata["error"] = str(exc_val) if exc_val is not None else ""
        return False

    def to_metric(self) -> StageMetric:
        """Convert the recorded timing measurement to a ``StageMetric``."""
        return StageMetric(
            stage=self.stage,
            duration_ms=self.duration_ms,
            status=self.status,
            metadata=dict(self.metadata),
        )


def get_hardware_status(low_memory_mode: bool = True) -> HardwareStatus:
    """Collect host CPU and RAM usage metrics with graceful fallback.

    Args:
        low_memory_mode: Whether the runtime is operating in low-memory mode.

    Returns:
        Snapshot ``HardwareStatus`` schema.
    """
    plat = platform.platform()
    try:
        import psutil  # type: ignore[import-untyped]

        mem = psutil.virtual_memory()
        cpu = float(psutil.cpu_percent(interval=None))
        bytes_per_gb = float(1024**3)
        return HardwareStatus(
            cpu_percent=round(cpu, 2),
            ram_total_gb=round(mem.total / bytes_per_gb, 2),
            ram_available_gb=round(mem.available / bytes_per_gb, 2),
            ram_used_percent=round(float(mem.percent), 2),
            low_memory_mode=low_memory_mode,
            platform=plat,
        )
    except Exception:
        return HardwareStatus(
            cpu_percent=0.0,
            ram_total_gb=0.0,
            ram_available_gb=0.0,
            ram_used_percent=0.0,
            low_memory_mode=low_memory_mode,
            platform=plat,
        )


__all__ = [
    "JsonLogFormatter",
    "setup_logging",
    "get_logger",
    "StageTimer",
    "get_hardware_status",
]
