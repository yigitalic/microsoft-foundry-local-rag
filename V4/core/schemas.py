"""Locked Pydantic v2 cross-phase data contracts for V4.0."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


def _utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class V4BaseModel(BaseModel):
    """Base Pydantic v2 model preserving enum instances across phases."""

    model_config = ConfigDict(use_enum_values=False)


class FileType(str, Enum):
    """Supported document and source file categories."""

    TEXT = "text"
    MARKDOWN = "markdown"
    PDF = "pdf"
    DOCX = "docx"
    CSV = "csv"
    XLSX = "xlsx"
    PYTHON = "python"
    JAVASCRIPT = "javascript"
    TYPESCRIPT = "typescript"
    JSON = "json"
    HTML = "html"
    WEB = "web"
    CODE = "code"
    OTHER = "other"


class ChunkLevel(str, Enum):
    """Hierarchical chunk granularity."""

    PARENT = "parent"
    CHILD = "child"


class IntentType(str, Enum):
    """High-level query routing intents."""

    DIRECT_CHAT = "DIRECT_CHAT"
    RAG_QA = "RAG_QA"
    TABULAR_ANALYSIS = "TABULAR_ANALYSIS"
    MULTI_DOC_SYNTHESIS = "MULTI_DOC_SYNTHESIS"
    CATALOG_QUERY = "CATALOG_QUERY"


class CRAGGrade(str, Enum):
    """Corrective RAG relevance grades."""

    HIGH = "HIGH"
    AMBIGUOUS = "AMBIGUOUS"
    LOW = "LOW"


class StreamEventType(str, Enum):
    """Server-sent event types emitted during streaming execution."""

    STAGE_START = "stage_start"
    STAGE_END = "stage_end"
    TOKEN = "token"
    CITATION = "citation"
    TRACE = "trace"
    ERROR = "error"
    DONE = "done"


class ChatRole(str, Enum):
    """Conversation message author roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ModelKind(str, Enum):
    """Managed Foundry Local model categories."""

    LLM = "llm"
    EMBEDDING = "embedding"


class HardwareStatus(V4BaseModel):
    """Host CPU and memory snapshot."""

    cpu_percent: float
    ram_total_gb: float
    ram_available_gb: float
    ram_used_percent: float
    low_memory_mode: bool
    platform: str


class ModelInfo(V4BaseModel):
    """Runtime lifecycle status for a managed model."""

    alias: str
    model_id: str
    kind: ModelKind
    loaded: bool
    mock: bool
    last_used_at: Optional[datetime] = None
    idle_seconds: Optional[float] = None
    embedding_dim: Optional[int] = None


class StageMetric(V4BaseModel):
    """Execution metric for a single pipeline stage."""

    stage: str
    duration_ms: float
    status: str = "ok"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PipelineTrace(V4BaseModel):
    """Structured telemetry trace for an end-to-end query execution."""

    trace_id: str
    query: str
    rewritten_query: Optional[str] = None
    intent: Optional[IntentType] = None
    expanded_queries: list[str] = Field(default_factory=list)
    hyde_document: Optional[str] = None
    crag_grade: Optional[CRAGGrade] = None
    crag_retries: int = 0
    cache_hit: bool = False
    retrieved_child_count: int = 0
    retrieved_parent_count: int = 0
    reranked: bool = False
    stages: list[StageMetric] = Field(default_factory=list)
    total_duration_ms: float = 0.0
    error: Optional[str] = None

    def add_stage(self, metric: StageMetric) -> None:
        """Append a stage metric and update cumulative duration."""
        self.stages.append(metric)
        self.total_duration_ms = round(
            sum(stage.duration_ms for stage in self.stages), 3
        )


class CollectionInfo(V4BaseModel):
    """Metadata summary for a knowledge base collection."""

    id: str
    name: str
    description: str = ""
    created_at: datetime = Field(default_factory=_utc_now)
    document_count: int = 0
    chunk_count: int = 0


class DocumentRecord(V4BaseModel):
    """Persisted metadata record for an ingested document."""

    id: str
    collection_id: str
    source_path: str
    filename: str
    file_type: FileType
    sha256: str
    byte_size: int = 0
    title: str = ""
    summary: str = ""
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)


class ChunkRecord(V4BaseModel):
    """Hierarchical parent or child chunk extracted from a document."""

    id: str
    document_id: str
    collection_id: str
    parent_id: Optional[str] = None
    level: ChunkLevel
    chunk_index: int
    content: str
    token_count: int = 0
    section_path: str = ""
    page_number: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    source_file: str = ""
    file_type: FileType = FileType.TEXT
    metadata: dict[str, Any] = Field(default_factory=dict)


class TabularDatasetRecord(V4BaseModel):
    """Schema and preview metadata for an ingested CSV/XLSX table."""

    id: str
    document_id: str
    collection_id: str
    table_name: str
    source_file: str
    sheet_name: Optional[str] = None
    columns: list[str]
    column_types: dict[str, str] = Field(default_factory=dict)
    row_count: int = 0
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utc_now)


class IngestionResult(V4BaseModel):
    """Summary returned after an ingestion batch completes."""

    collection_id: str
    processed_files: int = 0
    skipped_files: int = 0
    failed_files: int = 0
    documents_added: int = 0
    parent_chunks_added: int = 0
    child_chunks_added: int = 0
    tabular_tables_added: int = 0
    errors: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


class MigrationReport(V4BaseModel):
    """Summary returned after migrating a legacy knowledge base into V4."""

    source_db: str
    target_db: str
    collection_id: str
    documents_migrated: int = 0
    parents_migrated: int = 0
    children_migrated: int = 0
    sessions_migrated: int = 0
    messages_migrated: int = 0
    warnings: list[str] = Field(default_factory=list)
    duration_ms: float = 0.0


class Citation(V4BaseModel):
    """Grounded citation pointing back to a retrieved chunk."""

    index: int
    chunk_id: str
    document_id: str
    source_file: str
    section_path: str = ""
    page_number: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    snippet: str = ""
    score: float = 0.0
    verified: bool = True


class ChatMessage(V4BaseModel):
    """Single message persisted in a conversation session."""

    id: Optional[int] = None
    session_id: str
    role: ChatRole
    content: str
    citations: list[Citation] = Field(default_factory=list)
    trace_id: Optional[str] = None
    created_at: datetime = Field(default_factory=_utc_now)


class ChatSession(V4BaseModel):
    """Conversation session metadata."""

    id: str
    title: str
    collection_id: str = "default"
    created_at: datetime = Field(default_factory=_utc_now)
    updated_at: datetime = Field(default_factory=_utc_now)
    message_count: int = 0


class SearchFilter(V4BaseModel):
    """Filter constraints applied during retrieval."""

    collection_id: str = "default"
    file_types: Optional[list[FileType]] = None
    source_files: Optional[list[str]] = None
    tags: Optional[list[str]] = None


class RetrievedChunk(V4BaseModel):
    """Chunk enriched with multi-stage retrieval and reranking scores."""

    chunk: ChunkRecord
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    matched_child_ids: list[str] = Field(default_factory=list)
    expanded_from_neighbors: bool = False


class QueryRequest(V4BaseModel):
    """Inbound query request contract shared by API and agent layers."""

    query: str
    collection_id: str = "default"
    session_id: Optional[str] = None
    top_k: Optional[int] = None
    filters: Optional[SearchFilter] = None
    use_reranker: Optional[bool] = None
    use_multi_query: Optional[bool] = None
    use_hyde: Optional[bool] = None
    use_crag: Optional[bool] = None
    use_cache: bool = True
    stream: bool = False


class QueryResponse(V4BaseModel):
    """Structured answer response returned by the RAG agent."""

    answer: str
    intent: IntentType
    citations: list[Citation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    abstained: bool = False
    sql_executed: Optional[str] = None
    tabular_result: Optional[list[dict[str, Any]]] = None
    trace: PipelineTrace


class StreamEvent(V4BaseModel):
    """Single event emitted during streaming agent responses."""

    event_type: StreamEventType
    data: Any = None
    stage: Optional[str] = None
    timestamp: datetime = Field(default_factory=_utc_now)


class EvalCase(V4BaseModel):
    """Benchmark evaluation case definition."""

    id: str
    category: str
    question: str
    expected_answer_keywords: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    expect_abstention: bool = False
    collection_id: str = "default"


class EvalCaseResult(V4BaseModel):
    """Evaluation outcome for a single benchmark case."""

    case_id: str
    category: str
    question: str
    answer: str
    retrieved_sources: list[str] = Field(default_factory=list)
    citation_count: int = 0
    abstained: bool = False
    source_recall: float = 0.0
    keyword_hit_rate: float = 0.0
    faithfulness: float = 0.0
    relevance: float = 0.0
    abstention_correct: Optional[bool] = None
    latency_ms: float = 0.0
    explanation: str = ""


class EvalRunSummary(V4BaseModel):
    """Aggregate summary across an evaluation benchmark run."""

    run_id: str
    timestamp: datetime = Field(default_factory=_utc_now)
    mock_mode: bool
    total_cases: int
    avg_source_recall: float
    avg_keyword_hit_rate: float
    avg_faithfulness: float
    avg_relevance: float
    abstention_accuracy: Optional[float] = None
    avg_latency_ms: float
    results: list[EvalCaseResult] = Field(default_factory=list)


__all__ = [
    "V4BaseModel",
    "FileType",
    "ChunkLevel",
    "IntentType",
    "CRAGGrade",
    "StreamEventType",
    "ChatRole",
    "ModelKind",
    "HardwareStatus",
    "ModelInfo",
    "StageMetric",
    "PipelineTrace",
    "CollectionInfo",
    "DocumentRecord",
    "ChunkRecord",
    "TabularDatasetRecord",
    "IngestionResult",
    "MigrationReport",
    "Citation",
    "ChatMessage",
    "ChatSession",
    "SearchFilter",
    "RetrievedChunk",
    "QueryRequest",
    "QueryResponse",
    "StreamEvent",
    "EvalCase",
    "EvalCaseResult",
    "EvalRunSummary",
]
