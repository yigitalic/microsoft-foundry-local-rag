"""FastAPI REST and Server-Sent Events (SSE) backend for Foundry Local RAG V4.0."""

from __future__ import annotations

import hmac
from collections.abc import Iterator
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, model_validator

from V4.agents.orchestrator import RAGOrchestrator
from V4.core.config import AppConfig, load_config
from V4.core.exceptions import (
    ConfigurationError,
    FoundryRAGError,
    IngestionError,
    SecurityError,
    StorageError,
    TabularQueryError,
)
from V4.core.logging_utils import get_hardware_status, get_logger, setup_logging
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    ChatMessage,
    ChatSession,
    CollectionInfo,
    EvalCase,
    EvalRunSummary,
    IngestionResult,
    QueryRequest,
    QueryResponse,
)
from V4.eval.evaluator import RAGEvaluator
from V4.ingestion.pipeline import IngestionPipeline
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore

logger = get_logger(__name__)


class CreateCollectionRequest(BaseModel):
    """Request payload for creating a new knowledge base collection."""

    name: str = Field(..., min_length=1)
    description: str = ""
    collection_id: Optional[str] = None


class IngestRequest(BaseModel):
    """Request payload for ingesting a file, directory, or web URL."""

    collection_id: str = "default"
    file_path: Optional[str] = None
    dir_path: Optional[str] = None
    url: Optional[str] = None
    recursive: bool = True
    force: bool = False

    @model_validator(mode="after")
    def _validate_single_source(self) -> IngestRequest:
        """Ensure exactly one of file_path, dir_path, or url is provided."""
        provided = [
            bool(self.file_path and self.file_path.strip()),
            bool(self.dir_path and self.dir_path.strip()),
            bool(self.url and self.url.strip()),
        ]
        if sum(provided) != 1:
            raise ValueError(
                "Exactly one of 'file_path', 'dir_path', or 'url' must be provided."
            )
        return self


class CreateSessionRequest(BaseModel):
    """Request payload for creating a persistent chat session."""

    title: str = "Yeni Sohbet"
    collection_id: str = "default"


class EvalRunRequest(BaseModel):
    """Request payload for executing an automated RAG evaluation benchmark."""

    collection_id: str = "default"
    cases: Optional[list[EvalCase]] = None


def _serialize_model_status(
    model_manager: FoundryModelManager,
) -> dict[str, dict[str, Any]]:
    """Convert ``FoundryModelManager.get_model_status()`` to JSON-ready dict."""
    raw = model_manager.get_model_status()
    return {
        kind.value: info.model_dump(mode="json") for kind, info in raw.items()
    }


def create_app(
    config: Optional[AppConfig] = None,
    db: Optional[DatabaseManager] = None,
    model_manager: Optional[FoundryModelManager] = None,
    orchestrator: Optional[RAGOrchestrator] = None,
    ingestion_pipeline: Optional[IngestionPipeline] = None,
) -> FastAPI:
    """Construct a configured FastAPI application with full dependency injection.

    Args:
        config: Optional ``AppConfig``; defaults to ``load_config()``.
        db: Optional ``DatabaseManager`` instance.
        model_manager: Optional ``FoundryModelManager`` instance.
        orchestrator: Optional ``RAGOrchestrator`` instance.
        ingestion_pipeline: Optional ``IngestionPipeline`` instance.

    Returns:
        Configured ``FastAPI`` application exposing REST and SSE endpoints.
    """
    cfg = config or load_config()
    setup_logging(cfg.logging)

    db_mgr = db or DatabaseManager(cfg.storage)
    mm = model_manager or FoundryModelManager(config=cfg.models)
    memory_store = (
        orchestrator.memory if orchestrator is not None else ChatMemoryStore(db=db_mgr)
    )
    orch = orchestrator or RAGOrchestrator(
        config=cfg,
        db=db_mgr,
        model_manager=mm,
        memory=memory_store,
    )
    pipeline = ingestion_pipeline or IngestionPipeline(
        db=db_mgr,
        model_manager=mm,
        config=cfg.ingestion,
    )
    evaluator = RAGEvaluator(orchestrator=orch, model_manager=mm)

    app = FastAPI(
        title="Microsoft Foundry Local RAG V4.0 API",
        version=cfg.version,
        description=(
            "Local-first Agentic CRAG REST & SSE API powered by Microsoft Foundry Local."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.api.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose services on app.state for inspection or lifecycle hooks.
    app.state.config = cfg
    app.state.db = db_mgr
    app.state.model_manager = mm
    app.state.orchestrator = orch
    app.state.ingestion_pipeline = pipeline
    app.state.memory = memory_store
    app.state.evaluator = evaluator

    expected_api_key = cfg.api.api_key

    def require_api_key(
        x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    ) -> str:
        """Verify ``X-API-Key`` header using constant-time comparison."""
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )
        return x_api_key

    # ------------------------------------------------------------------
    # Global Exception Handlers
    # ------------------------------------------------------------------

    @app.exception_handler(SecurityError)
    async def _handle_security_error(
        _request: Request,
        exc: SecurityError,
    ) -> JSONResponse:
        logger.warning("API SecurityError: %s", exc)
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content=exc.to_dict(),
        )

    @app.exception_handler(ConfigurationError)
    @app.exception_handler(IngestionError)
    @app.exception_handler(StorageError)
    @app.exception_handler(TabularQueryError)
    async def _handle_bad_request_error(
        _request: Request,
        exc: FoundryRAGError,
    ) -> JSONResponse:
        logger.warning("API client error (%s): %s", type(exc).__name__, exc)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=exc.to_dict(),
        )

    @app.exception_handler(FoundryRAGError)
    async def _handle_internal_rag_error(
        _request: Request,
        exc: FoundryRAGError,
    ) -> JSONResponse:
        logger.error("API internal FoundryRAGError (%s): %s", type(exc).__name__, exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=exc.to_dict(),
        )

    # ------------------------------------------------------------------
    # Health & Models
    # ------------------------------------------------------------------

    @app.get("/health", tags=["System"])
    def health() -> dict[str, Any]:
        """Public liveness and readiness probe."""
        return {
            "status": "ok",
            "version": cfg.version,
            "mock_mode": mm.mock,
            "database": db_mgr.check_integrity(),
            "hardware": get_hardware_status(
                low_memory_mode=cfg.models.low_memory_mode
            ).model_dump(mode="json"),
            "stats": db_mgr.get_stats(),
        }

    @app.get(
        "/models",
        tags=["Models"],
        dependencies=[Depends(require_api_key)],
    )
    def get_models() -> dict[str, dict[str, Any]]:
        """Return runtime lifecycle status for managed LLM and embedding models."""
        return _serialize_model_status(mm)

    @app.post(
        "/models/unload",
        tags=["Models"],
        dependencies=[Depends(require_api_key)],
    )
    def unload_models() -> dict[str, Any]:
        """Unload all loaded models and return refreshed model status."""
        mm.unload_all()
        return {
            "unloaded": True,
            "models": _serialize_model_status(mm),
        }

    # ------------------------------------------------------------------
    # Collections
    # ------------------------------------------------------------------

    @app.get(
        "/collections",
        response_model=list[CollectionInfo],
        tags=["Collections"],
        dependencies=[Depends(require_api_key)],
    )
    def list_collections() -> list[CollectionInfo]:
        """List all knowledge base collections."""
        return db_mgr.list_collections()

    @app.post(
        "/collections",
        response_model=CollectionInfo,
        status_code=status.HTTP_201_CREATED,
        tags=["Collections"],
        dependencies=[Depends(require_api_key)],
    )
    def create_collection(payload: CreateCollectionRequest) -> CollectionInfo:
        """Create a new knowledge base collection."""
        return db_mgr.create_collection(
            name=payload.name,
            description=payload.description,
            collection_id=payload.collection_id,
        )

    @app.delete(
        "/collections/{collection_id}",
        tags=["Collections"],
        dependencies=[Depends(require_api_key)],
    )
    def delete_collection(collection_id: str) -> dict[str, Any]:
        """Delete a non-default knowledge base collection."""
        if collection_id == "default":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The 'default' collection cannot be deleted.",
            )
        deleted = db_mgr.delete_collection(collection_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Collection '{collection_id}' not found.",
            )
        return {"deleted": True, "collection_id": collection_id}

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    @app.post(
        "/ingest",
        response_model=IngestionResult,
        tags=["Ingestion"],
        dependencies=[Depends(require_api_key)],
    )
    def ingest(payload: IngestRequest) -> IngestionResult:
        """Ingest a local file, directory, or web URL into a collection."""
        if payload.file_path:
            return pipeline.ingest_file(
                file_path=payload.file_path,
                collection_id=payload.collection_id,
                force=payload.force,
            )
        if payload.dir_path:
            return pipeline.ingest_directory(
                dir_path=payload.dir_path,
                collection_id=payload.collection_id,
                recursive=payload.recursive,
                force=payload.force,
            )
        if payload.url:
            return pipeline.ingest_url(
                url=payload.url,
                collection_id=payload.collection_id,
                force=payload.force,
            )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Exactly one of file_path, dir_path, or url must be specified.",
        )

    # ------------------------------------------------------------------
    # Query & Streaming SSE
    # ------------------------------------------------------------------

    @app.post(
        "/query",
        response_model=QueryResponse,
        tags=["Query"],
        dependencies=[Depends(require_api_key)],
    )
    def query(payload: QueryRequest) -> QueryResponse:
        """Execute a synchronous Agentic CRAG query."""
        return orch.query(payload)

    @app.post(
        "/query/stream",
        tags=["Query"],
        dependencies=[Depends(require_api_key)],
    )
    def query_stream(payload: QueryRequest) -> StreamingResponse:
        """Execute a streaming Agentic CRAG query emitting Server-Sent Events."""
        stream_req = payload.model_copy(update={"stream": True})

        def _event_generator() -> Iterator[str]:
            for event in orch.query_stream(stream_req):
                yield (
                    f"event: {event.event_type.value}\n"
                    f"data: {event.model_dump_json()}\n\n"
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Chat Sessions
    # ------------------------------------------------------------------

    @app.get(
        "/sessions",
        response_model=list[ChatSession],
        tags=["Sessions"],
        dependencies=[Depends(require_api_key)],
    )
    def list_sessions(
        collection_id: Optional[str] = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[ChatSession]:
        """List conversation sessions ordered by most recently updated."""
        return memory_store.list_sessions(collection_id=collection_id, limit=limit)

    @app.post(
        "/sessions",
        response_model=ChatSession,
        status_code=status.HTTP_201_CREATED,
        tags=["Sessions"],
        dependencies=[Depends(require_api_key)],
    )
    def create_session(payload: CreateSessionRequest) -> ChatSession:
        """Create a new persistent conversation session."""
        return memory_store.create_session(
            title=payload.title,
            collection_id=payload.collection_id,
        )

    @app.get(
        "/sessions/{session_id}/messages",
        response_model=list[ChatMessage],
        tags=["Sessions"],
        dependencies=[Depends(require_api_key)],
    )
    def get_session_messages(
        session_id: str,
        limit: Optional[int] = Query(default=None, ge=1, le=1000),
    ) -> list[ChatMessage]:
        """Retrieve messages for a specific conversation session."""
        if memory_store.get_session(session_id) is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat session '{session_id}' not found.",
            )
        return memory_store.get_messages(session_id=session_id, limit=limit)

    @app.delete(
        "/sessions/{session_id}",
        tags=["Sessions"],
        dependencies=[Depends(require_api_key)],
    )
    def delete_session(session_id: str) -> dict[str, Any]:
        """Delete a conversation session and its messages."""
        deleted = memory_store.delete_session(session_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Chat session '{session_id}' not found.",
            )
        return {"deleted": True, "session_id": session_id}

    # ------------------------------------------------------------------
    # Evaluation Benchmark
    # ------------------------------------------------------------------

    @app.post(
        "/eval/run",
        response_model=EvalRunSummary,
        tags=["Evaluation"],
        dependencies=[Depends(require_api_key)],
    )
    def run_eval(payload: EvalRunRequest) -> EvalRunSummary:
        """Run the automated RAG evaluation suite."""
        return evaluator.run(
            cases=payload.cases,
            collection_id=payload.collection_id,
        )

    return app


__all__ = [
    "CreateCollectionRequest",
    "IngestRequest",
    "CreateSessionRequest",
    "EvalRunRequest",
    "create_app",
]
