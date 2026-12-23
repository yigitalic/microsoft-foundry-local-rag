"""Comprehensive offline unit tests for V4/core/."""

from __future__ import annotations

import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from V4.core import (
    AgentError,
    AppConfig,
    ChatMessage,
    ChatRole,
    ChatSession,
    ChunkLevel,
    ChunkRecord,
    Citation,
    CollectionInfo,
    ConfigurationError,
    CRAGGrade,
    DocumentRecord,
    EmbeddingError,
    EvalCase,
    EvalCaseResult,
    EvalRunSummary,
    FileType,
    FoundryModelManager,
    FoundryRAGError,
    HardwareStatus,
    InferenceError,
    IngestionError,
    IngestionResult,
    IntentType,
    LoggingConfig,
    MigrationError,
    MigrationReport,
    ModelError,
    ModelInfo,
    ModelKind,
    ModelLoadError,
    ModelsConfig,
    PipelineTrace,
    QueryRequest,
    QueryResponse,
    RetrievalError,
    RetrievedChunk,
    SearchFilter,
    SecurityError,
    StageMetric,
    StageTimer,
    StorageError,
    StreamEvent,
    StreamEventType,
    TabularDatasetRecord,
    TabularQueryError,
    deep_merge,
    get_hardware_status,
    get_logger,
    load_config,
    setup_logging,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


def test_exception_hierarchy_and_details() -> None:
    """Verify inheritance tree and structured metadata payload."""
    assert issubclass(ConfigurationError, FoundryRAGError)
    assert issubclass(ModelError, FoundryRAGError)
    assert issubclass(ModelLoadError, ModelError)
    assert issubclass(InferenceError, ModelError)
    assert issubclass(EmbeddingError, ModelError)
    assert issubclass(StorageError, FoundryRAGError)
    assert issubclass(MigrationError, StorageError)
    assert issubclass(IngestionError, FoundryRAGError)
    assert issubclass(SecurityError, IngestionError)
    assert issubclass(RetrievalError, FoundryRAGError)
    assert issubclass(AgentError, FoundryRAGError)
    assert issubclass(TabularQueryError, AgentError)

    err = SecurityError("Blocked SSRF", details={"url": "http://127.0.0.1"})
    payload = err.to_dict()
    assert payload == {
        "error_type": "SecurityError",
        "message": "Blocked SSRF",
        "details": {"url": "http://127.0.0.1"},
    }
    assert "Blocked SSRF" in str(err)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_default_config_and_shipped_yaml_match() -> None:
    """Ensure AppConfig defaults and V4/config.yaml are identical."""
    defaults = AppConfig()
    yaml_cfg = load_config(yaml_path=Path("V4/config.yaml"))
    assert defaults.model_dump() == yaml_cfg.model_dump()


def test_config_precedence_and_deep_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Defaults < YAML < FOUNDRY_RAG_* env vars < explicit overrides."""
    yaml_file = tmp_path / "custom.yaml"
    yaml_file.write_text(
        """
models:
  llm_alias: "yaml-llm"
  embedding_dim: 256
  mock_mode: false
retrieval:
  final_top_k: 7
""".strip(),
        encoding="utf-8",
    )

    # Single nested env var must NOT clobber sibling keys from YAML.
    monkeypatch.setenv("FOUNDRY_RAG_MODELS__MOCK_MODE", "true")
    monkeypatch.setenv("FOUNDRY_RAG_API__PORT", "9090")

    cfg_env = load_config(yaml_path=yaml_file)
    assert cfg_env.models.llm_alias == "yaml-llm"
    assert cfg_env.models.embedding_dim == 256
    assert cfg_env.models.mock_mode is True
    assert cfg_env.api.port == 9090
    assert cfg_env.retrieval.final_top_k == 7

    # Explicit overrides beat env vars and YAML without dropping siblings.
    cfg_override = load_config(
        yaml_path=yaml_file,
        overrides={"models": {"mock_mode": False}, "api": {"port": 9999}},
    )
    assert cfg_override.models.llm_alias == "yaml-llm"
    assert cfg_override.models.mock_mode is False
    assert cfg_override.api.port == 9999


def test_deep_merge_non_mutating() -> None:
    """Verify deep_merge leaves input dictionaries unchanged."""
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    incoming = {"a": {"y": 20}}
    result = deep_merge(base, incoming)
    assert result == {"a": {"x": 1, "y": 20}, "b": 3}
    assert base == {"a": {"x": 1, "y": 2}, "b": 3}


@pytest.mark.parametrize(
    "overrides",
    [
        {"ingestion": {"child_chunk_chars": 200, "child_chunk_overlap": 200}},
        {"ingestion": {"parent_chunk_chars": 300, "child_chunk_chars": 400}},
        {"models": {"embedding_dim": 8}},
        {"logging": {"level": "INVALID_LEVEL"}},
    ],
)
def test_invalid_config_raises_configuration_error(overrides: dict) -> None:
    """Invalid configuration values must raise ConfigurationError."""
    with pytest.raises(ConfigurationError):
        load_config(overrides=overrides)


def test_missing_or_malformed_yaml_raises_configuration_error(tmp_path: Path) -> None:
    """Missing file, malformed YAML, or non-mapping root raises ConfigurationError."""
    with pytest.raises(ConfigurationError):
        load_config(yaml_path=tmp_path / "missing.yaml")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("models: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(yaml_path=bad_yaml)

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_config(yaml_path=list_yaml)


# ---------------------------------------------------------------------------
# Schemas Round-Trip Serialization
# ---------------------------------------------------------------------------


def test_all_schemas_json_round_trip() -> None:
    """Every locked Pydantic v2 schema must round-trip through JSON cleanly."""
    chunk = ChunkRecord(
        id="c1",
        document_id="d1",
        collection_id="default",
        parent_id="p1",
        level=ChunkLevel.CHILD,
        chunk_index=0,
        content="Örnek Türkçe içerik.",
        token_count=4,
        section_path="Giriş > Özet",
        page_number=1,
        line_start=1,
        line_end=3,
        source_file="rehber.md",
        file_type=FileType.MARKDOWN,
    )
    citation = Citation(
        index=1,
        chunk_id="c1",
        document_id="d1",
        source_file="rehber.md",
        section_path="Giriş",
        page_number=1,
        snippet="Örnek Türkçe içerik.",
        score=0.92,
    )
    stage = StageMetric(stage="retrieval", duration_ms=12.5, metadata={"k": 4})
    trace = PipelineTrace(trace_id="t1", query="örnek soru", intent=IntentType.RAG_QA)
    trace.add_stage(stage)
    assert trace.total_duration_ms == 12.5
    trace.add_stage(StageMetric(stage="llm", duration_ms=27.25))
    assert trace.total_duration_ms == 39.75

    retrieved = RetrievedChunk(
        chunk=chunk,
        vector_score=0.8,
        bm25_score=3.2,
        rrf_score=0.03,
        rerank_score=8.5,
        final_score=0.91,
        matched_child_ids=["c1"],
    )
    eval_case_res = EvalCaseResult(
        case_id="e1",
        category="rag",
        question="Soru?",
        answer="Cevap [1]",
        retrieved_sources=["rehber.md"],
        citation_count=1,
        source_recall=1.0,
        keyword_hit_rate=1.0,
        faithfulness=5.0,
        relevance=5.0,
        abstention_correct=True,
        latency_ms=42.0,
    )

    instances = [
        HardwareStatus(
            cpu_percent=12.5,
            ram_total_gb=16.0,
            ram_available_gb=8.0,
            ram_used_percent=50.0,
            low_memory_mode=True,
            platform="Windows",
        ),
        ModelInfo(
            alias="phi-4-mini",
            model_id="mock-phi-4-mini",
            kind=ModelKind.LLM,
            loaded=True,
            mock=True,
        ),
        stage,
        trace,
        CollectionInfo(id="default", name="Default", document_count=1, chunk_count=2),
        DocumentRecord(
            id="d1",
            collection_id="default",
            source_path="documents/rehber.md",
            filename="rehber.md",
            file_type=FileType.MARKDOWN,
            sha256="abc123",
            byte_size=128,
            title="Rehber",
            summary="Özet",
            tags=["staj"],
        ),
        chunk,
        TabularDatasetRecord(
            id="tbl1",
            document_id="d2",
            collection_id="default",
            table_name="sales",
            source_file="sales.csv",
            columns=["product", "amount"],
            column_types={"product": "TEXT", "amount": "REAL"},
            row_count=2,
            sample_rows=[{"product": "A", "amount": 10}],
        ),
        IngestionResult(collection_id="default", processed_files=1, documents_added=1),
        MigrationReport(
            source_db="knowledge_base.db",
            target_db="V4/data/knowledge_base_v4.db",
            collection_id="default",
            documents_migrated=3,
        ),
        citation,
        ChatMessage(
            id=1,
            session_id="s1",
            role=ChatRole.ASSISTANT,
            content="Merhaba [1]",
            citations=[citation],
            trace_id="t1",
        ),
        ChatSession(id="s1", title="Yeni Sohbet", message_count=1),
        SearchFilter(
            collection_id="default",
            file_types=[FileType.PDF, FileType.MARKDOWN],
            source_files=["rehber.md"],
            tags=["staj"],
        ),
        retrieved,
        QueryRequest(
            query="Soru?",
            filters=SearchFilter(file_types=[FileType.TEXT]),
            stream=True,
        ),
        QueryResponse(
            answer="Cevap [1]",
            intent=IntentType.RAG_QA,
            citations=[citation],
            retrieved_chunks=[retrieved],
            trace=trace,
        ),
        StreamEvent(event_type=StreamEventType.TOKEN, data="Mer", stage="generation"),
        EvalCase(
            id="e1",
            category="rag",
            question="Soru?",
            expected_answer_keywords=["cevap"],
            expected_sources=["rehber.md"],
        ),
        eval_case_res,
        EvalRunSummary(
            run_id="r1",
            mock_mode=True,
            total_cases=1,
            avg_source_recall=1.0,
            avg_keyword_hit_rate=1.0,
            avg_faithfulness=5.0,
            avg_relevance=5.0,
            abstention_accuracy=1.0,
            avg_latency_ms=42.0,
            results=[eval_case_res],
        ),
    ]

    for instance in instances:
        raw = instance.model_dump_json()
        restored = type(instance).model_validate_json(raw)
        assert restored == instance

    # Enums stay enum instances (use_enum_values=False)
    assert isinstance(chunk.level, ChunkLevel)
    assert isinstance(chunk.file_type, FileType)
    assert isinstance(trace.intent, IntentType)
    assert CRAGGrade.HIGH.value == "HIGH"


# ---------------------------------------------------------------------------
# Logging & Telemetry
# ---------------------------------------------------------------------------


def test_setup_logging_idempotent_and_json_format(tmp_path: Path) -> None:
    """setup_logging must never duplicate handlers and must write valid JSON."""
    log_file = tmp_path / "logs" / "v4.jsonl"
    cfg = LoggingConfig(level="INFO", json_format=True, log_file=str(log_file))

    logger1 = setup_logging(cfg)
    assert len(logger1.handlers) == 2

    logger2 = setup_logging(cfg)
    assert logger2 is logger1
    assert len(logger2.handlers) == 2

    mod_logger = get_logger("tests.sample")
    mod_logger.info("yapısal log testi")

    for handler in logger2.handlers:
        handler.flush()

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "V4.tests.sample"
    assert parsed["message"] == "yapısal log testi"

    # Clean up file handler to avoid locking temp directory on Windows.
    for handler in list(logger2.handlers):
        logger2.removeHandler(handler)
        handler.close()


def test_stage_timer_ok_and_error() -> None:
    """StageTimer measures duration and records error without swallowing it."""
    with StageTimer("retrieval", metadata={"top_k": 4}) as ok_timer:
        _ = sum(range(100))

    metric = ok_timer.to_metric()
    assert metric.stage == "retrieval"
    assert metric.status == "ok"
    assert metric.duration_ms >= 0.0
    assert metric.metadata == {"top_k": 4}

    with pytest.raises(ValueError, match="boom"):
        with StageTimer("broken_stage") as err_timer:
            raise ValueError("boom")

    err_metric = err_timer.to_metric()
    assert err_metric.status == "error"
    assert err_metric.metadata["error_type"] == "ValueError"
    assert err_metric.metadata["error"] == "boom"


def test_get_hardware_status() -> None:
    """Hardware snapshot returns valid positive RAM totals."""
    status = get_hardware_status(low_memory_mode=True)
    assert isinstance(status, HardwareStatus)
    assert status.low_memory_mode is True
    assert status.ram_total_gb > 0.0
    assert 0.0 <= status.ram_used_percent <= 100.0
    assert status.platform


# ---------------------------------------------------------------------------
# FoundryModelManager (mock=True & lazy import guarantees)
# ---------------------------------------------------------------------------


def test_mock_mode_never_imports_foundry_sdk(
    mock_model_manager: FoundryModelManager,
) -> None:
    """foundry_local_sdk must remain unloaded during full mock workflow."""
    _ = mock_model_manager.embed(["Merhaba dünya"])
    _ = mock_model_manager.chat([{"role": "user", "content": "Selam"}])
    assert "foundry_local_sdk" not in sys.modules


def test_mock_embeddings_deterministic_normalized_and_semantic(
    mock_model_manager: FoundryModelManager,
) -> None:
    """Embeddings must be deterministic float32, L2-normalized, and semantically ordered."""
    dim = mock_model_manager.config.embedding_dim

    empty = mock_model_manager.embed([])
    assert empty.shape == (0, dim)
    assert empty.dtype == np.float32

    with pytest.raises(EmbeddingError):
        mock_model_manager.embed(["valid", "   "])
    with pytest.raises(EmbeddingError):
        mock_model_manager.embed_one("")

    t1 = "Microsoft Foundry Local üzerinde yerel yapay zeka modelleri çalıştırılır."
    t2 = "Yerel yapay zeka modelleri Foundry Local ile cihazda çalışır."
    t3 = "Kışın kayak merkezlerinde kar yağışı ve telesiyej yoğunluğu artar."

    v1_a = mock_model_manager.embed_one(t1)
    v1_b = mock_model_manager.embed_one(t1)
    assert v1_a.shape == (dim,)
    assert v1_a.dtype == np.float32
    np.testing.assert_array_equal(v1_a, v1_b)

    batch = mock_model_manager.embed([t1, t2, t3])
    assert batch.shape == (3, dim)
    assert batch.dtype == np.float32
    norms = np.linalg.norm(batch, axis=1)
    np.testing.assert_allclose(norms, np.ones(3, dtype=np.float32), atol=1e-5)

    sim_related = float(np.dot(batch[0], batch[1]))
    sim_unrelated = float(np.dot(batch[0], batch[2]))
    assert sim_related > sim_unrelated
    assert sim_related > 0.3


def test_low_memory_mutual_exclusion() -> None:
    """low_memory_mode=True keeps at most one model loaded; False allows both."""
    mgr_low = FoundryModelManager(
        config=ModelsConfig(mock_mode=True, low_memory_mode=True, embedding_dim=64)
    )
    assert not mgr_low.is_loaded(ModelKind.LLM)
    assert not mgr_low.is_loaded(ModelKind.EMBEDDING)

    mgr_low.embed(["merhaba"])
    assert mgr_low.is_loaded(ModelKind.EMBEDDING)
    assert not mgr_low.is_loaded(ModelKind.LLM)

    mgr_low.chat([{"role": "user", "content": "merhaba"}])
    assert mgr_low.is_loaded(ModelKind.LLM)
    assert not mgr_low.is_loaded(ModelKind.EMBEDDING)

    mgr_low.embed(["tekrar"])
    assert mgr_low.is_loaded(ModelKind.EMBEDDING)
    assert not mgr_low.is_loaded(ModelKind.LLM)

    with FoundryModelManager(
        config=ModelsConfig(mock_mode=True, low_memory_mode=False, embedding_dim=64)
    ) as mgr_dual:
        mgr_dual.embed(["merhaba"])
        mgr_dual.chat([{"role": "user", "content": "merhaba"}])
        assert mgr_dual.is_loaded(ModelKind.EMBEDDING)
        assert mgr_dual.is_loaded(ModelKind.LLM)
        status = mgr_dual.get_model_status()
        assert status[ModelKind.EMBEDDING].embedding_dim == 64
        assert status[ModelKind.LLM].loaded is True
    assert not mgr_dual.is_loaded(ModelKind.EMBEDDING)
    assert not mgr_dual.is_loaded(ModelKind.LLM)


def test_idle_unload_ttl_deterministic() -> None:
    """unload_idle_models(now=...) unloads stale models without sleeping."""
    mgr = FoundryModelManager(
        config=ModelsConfig(
            mock_mode=True,
            low_memory_mode=False,
            idle_unload_seconds=120,
            embedding_dim=64,
        )
    )
    mgr.embed(["test"])
    mgr.chat([{"role": "user", "content": "test"}])

    base_now = time.monotonic()
    assert mgr.unload_idle_models(now=base_now + 60.0) == []
    assert mgr.is_loaded(ModelKind.EMBEDDING)
    assert mgr.is_loaded(ModelKind.LLM)

    unloaded = mgr.unload_idle_models(now=base_now + 125.0)
    assert set(unloaded) == {ModelKind.EMBEDDING, ModelKind.LLM}
    assert not mgr.is_loaded(ModelKind.EMBEDDING)
    assert not mgr.is_loaded(ModelKind.LLM)


def test_thread_safety_concurrent_calls(
    mock_model_manager: FoundryModelManager,
) -> None:
    """Concurrent embed and chat calls must succeed cleanly under RLock."""

    def worker(i: int) -> tuple[int, np.ndarray, str]:
        vec = mock_model_manager.embed_one(f"Belge {i} hakkında sorgu")
        reply = mock_model_manager.chat(
            [{"role": "user", "content": f"Merhaba {i}"}]
        )
        return i, vec, reply

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(24)))

    assert len(results) == 24
    for _, vec, reply in results:
        assert vec.shape == (mock_model_manager.config.embedding_dim,)
        assert vec.dtype == np.float32
        assert isinstance(reply, str) and reply


def test_smart_mock_llm_rules(mock_model_manager: FoundryModelManager) -> None:
    """Validate all rule-based mock LLM responses including streaming & hook."""
    # 1. Reranker JSON
    rerank_out = mock_model_manager.chat(
        [
            {"role": "system", "content": "Rerank candidates and return JSON scores."},
            {
                "role": "user",
                "content": (
                    "Query: final staj raporu teslim tarihi\n"
                    "[1] Final staj raporu son teslim tarihi 15 Eylül Cuma günüdür.\n"
                    "[2] Şirket yemekhanesi öğle saatlerinde hizmet verir."
                ),
            },
        ]
    )
    rerank_data = json.loads(rerank_out)
    assert len(rerank_data["scores"]) == 2
    assert rerank_data["scores"][0]["score"] > rerank_data["scores"][1]["score"]

    # 2. Intent Router JSON
    intent_tab = json.loads(
        mock_model_manager.chat(
            [
                {"role": "system", "content": "Classify intent as JSON."},
                {"role": "user", "content": "CSV tablosundaki ortalama satış nedir?"},
            ]
        )
    )
    assert intent_tab["intent"] == "TABULAR_ANALYSIS"

    intent_chat = json.loads(
        mock_model_manager.chat(
            [
                {"role": "system", "content": "Classify intent as JSON."},
                {"role": "user", "content": "Merhaba!"},
            ]
        )
    )
    assert intent_chat["intent"] == "DIRECT_CHAT"

    intent_cat = json.loads(
        mock_model_manager.chat(
            [
                {"role": "system", "content": "Classify intent as JSON."},
                {"role": "user", "content": "Hangi belgeler yüklü listele"},
            ]
        )
    )
    assert intent_cat["intent"] == "CATALOG_QUERY"

    # 3. Query Rewrite & Multi-Query
    rewritten = mock_model_manager.chat(
        [
            {"role": "system", "content": "Rewrite the query clearly."},
            {"role": "user", "content": "Query: staj raporu ne zaman teslim edilecek?"},
        ]
    )
    assert rewritten and "?" not in rewritten

    multi = mock_model_manager.chat(
        [
            {"role": "system", "content": "Generate alternative multi-query variations."},
            {"role": "user", "content": "Query: Foundry Local donanım desteği"},
        ]
    )
    assert len(multi.splitlines()) == 2

    # 4. HyDE
    hyde = mock_model_manager.chat(
        [
            {"role": "system", "content": "Write a hypothetical document (HyDE)."},
            {"role": "user", "content": "Query: embedding vektör boyutu"},
        ]
    )
    assert "embedding" in hyde.lower()

    # 5. CRAG Judge (HIGH and LOW)
    crag_high = json.loads(
        mock_model_manager.chat(
            [
                {"role": "system", "content": "CRAG judge: grade the relevance."},
                {
                    "role": "user",
                    "content": (
                        "Context: Final staj raporu son teslim tarihi 15 Eylül.\n"
                        "Question: Final staj raporu son teslim tarihi nedir?"
                    ),
                },
            ]
        )
    )
    assert crag_high["grade"] == "HIGH"

    crag_low = json.loads(
        mock_model_manager.chat(
            [
                {"role": "system", "content": "CRAG judge: grade the relevance."},
                {
                    "role": "user",
                    "content": (
                        "Context: İstanbul Boğazı vapur seferleri saat başı yapılır.\n"
                        "Question: Kuantum bilgisayar kübit hata düzeltme oranı nedir?"
                    ),
                },
            ]
        )
    )
    assert crag_low["grade"] == "LOW"

    # 6. Tabular SQL
    sql_out = mock_model_manager.chat(
        [
            {"role": "system", "content": "Generate SQLite query."},
            {
                "role": "user",
                "content": "CREATE TABLE sales_q3 (product TEXT, revenue REAL);",
            },
        ]
    )
    assert sql_out.upper().startswith("SELECT ")
    assert "sales_q3" in sql_out

    # 7. Summary / Tags
    summary_out = mock_model_manager.chat(
        [
            {"role": "system", "content": "Summarize and tag this text."},
            {"role": "user", "content": "Foundry Local ile yerel belge arama sistemi."},
        ]
    )
    assert "Summary:" in summary_out and "Tags:" in summary_out

    # 8. Evaluator Judge
    eval_out = mock_model_manager.chat(
        [
            {"role": "system", "content": "Evaluate faithfulness and relevance."},
            {
                "role": "user",
                "content": (
                    "Context: Toplantı Salı günü saat 10:00'da yapılır.\n"
                    "Question: Toplantı ne zaman?\n"
                    "Answer: Toplantı Salı günü saat 10:00'da yapılır."
                ),
            },
        ]
    )
    assert "Faithfulness:" in eval_out and "Relevance:" in eval_out

    # 9. Cited RAG QA & Abstention
    rag_answer = mock_model_manager.chat(
        [
            {
                "role": "user",
                "content": (
                    "Context:\n"
                    "[1] Haftalık mentor toplantısı Salı günü saat 14:00'te yapılır.\n"
                    "[2] Ofis yemek saati 12:30'da başlar.\n\n"
                    "Question: Haftalık mentor toplantısı ne zaman?"
                ),
            }
        ]
    )
    assert "[1]" in rag_answer
    assert "Salı" in rag_answer

    abstain = mock_model_manager.chat(
        [
            {
                "role": "user",
                "content": (
                    "Context:\n"
                    "[1] Haftalık mentor toplantısı Salı günü saat 14:00'te yapılır.\n\n"
                    "Question: Mars yüzeyindeki ortalama atmosfer basıncı kaç pascal?"
                ),
            }
        ]
    )
    assert abstain == "Getirilen kaynaklar bu konuyu içermiyor. Bu yüzden soruyu yanıtlayamam."

    # 10. Streaming chat
    chunks = list(
        mock_model_manager.chat_stream(
            [{"role": "user", "content": "Kısa test mesajı"}]
        )
    )
    assert len(chunks) >= 1
    assert "".join(chunks).strip() == "Mock yanıt: Kısa test mesajı"

    # 11. Custom responder hook
    mock_model_manager.set_mock_responder(lambda _msgs: "özel-test-yanıtı")
    try:
        assert mock_model_manager.chat([{"role": "user", "content": "x"}]) == "özel-test-yanıtı"
    finally:
        mock_model_manager.set_mock_responder(None)
    assert mock_model_manager.chat([{"role": "user", "content": "selam"}]) == "Mock yanıt: selam"
