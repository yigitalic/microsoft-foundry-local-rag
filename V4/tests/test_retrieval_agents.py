"""Comprehensive 100% offline test suite for Faz 4 (V4/retrieval & V4/agents)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from V4.agents import (
    ABSTENTION_MESSAGE,
    CitationVerifier,
    CRAGJudge,
    IntentRouter,
    RAGOrchestrator,
    TabularAnalyst,
)
from V4.core.config import AppConfig, IngestionConfig, RetrievalConfig
from V4.core.exceptions import RetrievalError, TabularQueryError
from V4.core.model_manager import FoundryModelManager, _default_mock_llm
from V4.core.schemas import (
    ChatRole,
    ChunkLevel,
    ChunkRecord,
    CRAGGrade,
    FileType,
    IntentType,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SearchFilter,
    StreamEventType,
)
from V4.ingestion.pipeline import IngestionPipeline
from V4.retrieval import (
    BatchLLMReranker,
    HybridRetriever,
    HyDEGenerator,
    MultiQueryGenerator,
    QueryRewriter,
    weighted_rrf,
)
from V4.retrieval.hybrid import enforce_token_budget
from V4.storage.cache import QueryCache
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore
from V4.storage.vector_index import VectorIndex

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "documents"


@pytest.fixture
def ingested_env(
    mock_config: AppConfig,
    mock_model_manager: FoundryModelManager,
) -> tuple[AppConfig, DatabaseManager, FoundryModelManager, IngestionPipeline]:
    """Create an isolated V4 DB pre-indexed with the real ``documents/`` directory."""
    db = DatabaseManager(mock_config.storage)
    pipeline = IngestionPipeline(
        db=db,
        model_manager=mock_model_manager,
        config=IngestionConfig(
            parent_chunk_chars=600,
            child_chunk_chars=220,
            child_chunk_overlap=40,
            enable_llm_summary=True,
            enable_contextual_enrichment=False,
        ),
    )
    result = pipeline.ingest_directory(DOCS_DIR, collection_id="default")
    assert result.documents_added == 3
    assert result.tabular_tables_added == 1
    yield mock_config, db, mock_model_manager, pipeline
    db.close()


def _make_chunk(
    cid: str,
    content: str,
    doc_id: str = "doc_1",
    source_file: str = "sample.txt",
    level: ChunkLevel = ChunkLevel.PARENT,
    chunk_index: int = 0,
    token_count: int = 0,
    metadata: dict | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        id=cid,
        document_id=doc_id,
        collection_id="default",
        parent_id=None,
        level=level,
        chunk_index=chunk_index,
        content=content,
        token_count=token_count or max(1, len(content.split())),
        section_path="Bölüm 1",
        source_file=source_file,
        file_type=FileType.TEXT,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# 1. Query Transform Tests
# ---------------------------------------------------------------------------


def test_query_rewriter_skips_llm_without_history_and_rewrites_with_history(
    mock_model_manager: FoundryModelManager,
) -> None:
    calls: list[list[dict[str, str]]] = []

    def counting_responder(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        return _default_mock_llm(messages)

    mock_model_manager.set_mock_responder(counting_responder)
    rewriter = QueryRewriter(mock_model_manager)

    # Without history: must skip LLM completely
    no_hist = rewriter.rewrite("  Foundry Local   nedir?  ", history=None)
    assert no_hist == "Foundry Local nedir?"
    assert len(calls) == 0

    no_hist_empty = rewriter.rewrite("Staj süresi nedir?", history=[])
    assert no_hist_empty == "Staj süresi nedir?"
    assert len(calls) == 0

    # With history: invokes LLM rewrite rule (single cleaned query)
    history = [
        {"role": "user", "content": "Microsoft Foundry Local nedir?"},
        {"role": "assistant", "content": "Yerel cihazlarda çevrimdışı LLM çalıştıran SDK'dır."},
    ]
    rewritten = rewriter.rewrite("Hangi donanımları destekliyor?", history=history)
    assert len(calls) == 1
    assert isinstance(rewritten, str)
    assert len(rewritten) > 0
    assert "\n" not in rewritten


def test_multi_query_and_hyde_generators(
    mock_model_manager: FoundryModelManager,
) -> None:
    mq = MultiQueryGenerator(mock_model_manager)
    queries = mq.generate("Foundry Local donanım hızlandırma", num_variants=2)
    assert queries[0] == "Foundry Local donanım hızlandırma"
    assert len(queries) >= 2
    assert len(queries) <= 3
    # Ensure case-insensitive uniqueness
    lowered = [q.lower() for q in queries]
    assert len(lowered) == len(set(lowered))

    hyde = HyDEGenerator(mock_model_manager)
    passage = hyde.generate("Foundry Local hangi dilleri destekler?")
    assert isinstance(passage, str)
    assert len(passage) > 15
    assert "foundry" in passage.lower() or "belge" in passage.lower()


# ---------------------------------------------------------------------------
# 2. Weighted RRF & HybridRetriever Tests
# ---------------------------------------------------------------------------


def test_weighted_rrf_math_and_edge_cases() -> None:
    c1 = _make_chunk("c1", "alpha")
    c2 = _make_chunk("c2", "beta")
    c3 = _make_chunk("c3", "gamma")

    vec_list = [(c1, 0.9), (c2, 0.7)]
    bm25_list = [(c2, 5.0), (c3, 3.0)]

    fused = weighted_rrf([(vec_list, 0.6), (bm25_list, 0.4)], rrf_k=60)
    score_map = {chunk.id: score for chunk, score in fused}

    expected_c1 = 0.6 / 61.0
    expected_c2 = (0.6 / 62.0) + (0.4 / 61.0)
    expected_c3 = 0.4 / 62.0

    assert score_map["c1"] == pytest.approx(expected_c1, rel=1e-6)
    assert score_map["c2"] == pytest.approx(expected_c2, rel=1e-6)
    assert score_map["c3"] == pytest.approx(expected_c3, rel=1e-6)
    assert fused[0][0].id == "c2"

    # Empty lists handled safely
    assert weighted_rrf([([], 0.6), ([], 0.4)], rrf_k=60) == []

    # Invalid rrf_k raises RetrievalError
    with pytest.raises(RetrievalError):
        weighted_rrf([(vec_list, 1.0)], rrf_k=0)


def test_hybrid_retriever_parent_child_neighbors_budget_and_filters(
    ingested_env: tuple[AppConfig, DatabaseManager, FoundryModelManager, IngestionPipeline],
) -> None:
    _cfg, db, mm, _pipeline = ingested_env
    vector_index = VectorIndex(db)
    retriever = HybridRetriever(
        db=db,
        vector_index=vector_index,
        model_manager=mm,
        config=RetrievalConfig(
            vector_top_k=10,
            bm25_top_k=10,
            final_top_k=2,
            neighbor_window=1,
            max_context_tokens=3000,
        ),
    )

    chunks, stats = retriever.retrieve(
        query="Foundry Local ONNX Runtime donanım hızlandırma",
        filters=SearchFilter(collection_id="default"),
        expand_neighbors=True,
    )
    assert stats["child_candidates"] > 0
    assert stats["parent_candidates"] > 0
    assert len(chunks) >= 1
    # All primary results should resolve to parent level with matched_child_ids
    primary = [rc for rc in chunks if not rc.expanded_from_neighbors]
    assert len(primary) >= 1
    assert all(rc.chunk.level == ChunkLevel.PARENT for rc in primary)
    assert all(len(rc.matched_child_ids) >= 1 for rc in primary)
    assert any(rc.chunk.source_file == "foundry_local_info.txt" for rc in primary)

    # Neighbor expansion check: if a document has multiple parent chunks, neighbors are marked
    neighbors = [rc for rc in chunks if rc.expanded_from_neighbors]
    assert all(rc.expanded_from_neighbors for rc in neighbors)

    # SearchFilter by source_files restricts results strictly
    filtered_chunks, _ = retriever.retrieve(
        query="staj raporu son teslim tarihi",
        filters=SearchFilter(
            collection_id="default",
            source_files=["staj_rehberi.txt"],
        ),
        expand_neighbors=False,
    )
    assert len(filtered_chunks) >= 1
    assert all(rc.chunk.source_file == "staj_rehberi.txt" for rc in filtered_chunks)

    # Token budget enforcement including single oversized chunk truncation
    big_chunk = RetrievedChunk(
        chunk=_make_chunk("big_1", " ".join(["kelime"] * 500), token_count=500),
        rrf_score=0.05,
        final_score=0.05,
    )
    small_chunk = RetrievedChunk(
        chunk=_make_chunk("small_2", "kısa metin", token_count=2),
        rrf_score=0.04,
        final_score=0.04,
    )
    trimmed = enforce_token_budget([big_chunk, small_chunk], max_context_tokens=50)
    assert len(trimmed) == 1
    assert trimmed[0].chunk.token_count <= 50
    assert len(trimmed[0].chunk.content.split()) <= 50


# ---------------------------------------------------------------------------
# 3. BatchLLMReranker Tests
# ---------------------------------------------------------------------------


def test_batch_reranker_single_call_ranking_and_malformed_json_fallback(
    mock_model_manager: FoundryModelManager,
) -> None:
    call_count = 0

    def counting_responder(messages: list[dict[str, str]]) -> str:
        nonlocal call_count
        call_count += 1
        return _default_mock_llm(messages)

    mock_model_manager.set_mock_responder(counting_responder)

    c_low = RetrievedChunk(
        chunk=_make_chunk("c_low", "Hava durumu bugün güneşli ve sıcak olacak."),
        rrf_score=0.09,
        final_score=0.09,
    )
    c_mid = RetrievedChunk(
        chunk=_make_chunk("c_mid", "Staj toplantıları her Cuma yapılır."),
        rrf_score=0.05,
        final_score=0.05,
    )
    c_high = RetrievedChunk(
        chunk=_make_chunk(
            "c_high",
            "Microsoft Foundry Local ONNX Runtime GenAI kullanarak CPU GPU NPU hızlandırma sağlar.",
        ),
        rrf_score=0.01,
        final_score=0.01,
    )

    reranker = BatchLLMReranker(mock_model_manager)
    ranked = reranker.rerank(
        query="Foundry Local ONNX Runtime hızlandırma",
        candidates=[c_low, c_mid, c_high],
        top_k=2,
    )
    assert call_count == 1
    assert len(ranked) == 2
    assert ranked[0].chunk.id == "c_high"
    assert ranked[0].rerank_score is not None
    assert ranked[0].rerank_score > (ranked[1].rerank_score or 0.0)

    # Malformed JSON fallback preserves original RRF order without crashing
    mock_model_manager.set_mock_responder(lambda _msgs: "NOT_VALID_JSON {{{")
    fallback = reranker.rerank(
        query="Foundry Local",
        candidates=[c_low, c_mid, c_high],
        top_k=2,
    )
    assert [rc.chunk.id for rc in fallback] == ["c_low", "c_mid"]


# ---------------------------------------------------------------------------
# 4. IntentRouter Tests (All 5 Intents)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_intent"),
    [
        ("Merhaba", IntentType.DIRECT_CHAT),
        ("Staj raporu son teslim tarihi ne zaman?", IntentType.RAG_QA),
        ("CSV tablosundaki satır sayısı ve görev dağılımı nedir?", IntentType.TABULAR_ANALYSIS),
        ("Tüm belgeleri karşılaştır ve temel farkları sentezle", IntentType.MULTI_DOC_SYNTHESIS),
        ("Katalogda hangi belgeler yüklü, listele", IntentType.CATALOG_QUERY),
    ],
)
def test_intent_router_all_five_intents(
    mock_model_manager: FoundryModelManager,
    query: str,
    expected_intent: IntentType,
) -> None:
    router = IntentRouter(mock_model_manager)
    intent, reason = router.classify(query, has_tabular_datasets=True)
    assert intent == expected_intent
    assert isinstance(reason, str) and len(reason) > 0


# ---------------------------------------------------------------------------
# 5. CRAGJudge, Retry & Abstention Tests
# ---------------------------------------------------------------------------


def test_crag_judge_high_low_and_retry_flow(
    ingested_env: tuple[AppConfig, DatabaseManager, FoundryModelManager, IngestionPipeline],
) -> None:
    cfg, db, mm, _pipeline = ingested_env
    orchestrator = RAGOrchestrator(config=cfg, db=db, model_manager=mm)

    # 1) Relevant query -> HIGH grade and verified [1] citation
    resp = orchestrator.query(
        QueryRequest(
            query="Final staj raporunun son teslim tarihi nedir?",
            collection_id="default",
            use_cache=False,
        )
    )
    assert resp.intent == IntentType.RAG_QA
    assert resp.abstained is False
    assert resp.trace.crag_grade == CRAGGrade.HIGH
    assert len(resp.citations) >= 1
    assert all(c.verified for c in resp.citations)

    # 2) Custom responder: AMBIGUOUS on first CRAG call, HIGH on second -> crag_retries == 1
    crag_calls = 0

    def retry_responder(messages: list[dict[str, str]]) -> str:
        nonlocal crag_calls
        full = "\n".join(m.get("content", "") for m in messages).lower()
        if "crag" in full or "grade the relevance" in full:
            crag_calls += 1
            if crag_calls == 1:
                return json.dumps({"grade": "AMBIGUOUS", "reason": "First pass ambiguous."})
            return json.dumps({"grade": "HIGH", "reason": "Second pass strong match."})
        return _default_mock_llm(messages)

    mm.set_mock_responder(retry_responder)
    retry_resp = orchestrator.query(
        QueryRequest(
            query="Microsoft Foundry Local hangi dilleri destekler?",
            collection_id="default",
            use_cache=False,
        )
    )
    assert crag_calls == 2
    assert retry_resp.trace.crag_retries == 1
    assert retry_resp.trace.crag_grade == CRAGGrade.HIGH
    assert retry_resp.abstained is False

    # 3) Reset responder -> Out-of-domain query must abstain cleanly
    mm.set_mock_responder(None)
    abstain_resp = orchestrator.query(
        QueryRequest(
            query="Mars kolonisinde su vergisi kaç kredidir?",
            collection_id="default",
            use_cache=False,
        )
    )
    assert abstain_resp.abstained is True
    assert abstain_resp.answer == ABSTENTION_MESSAGE
    assert abstain_resp.citations == []


# ---------------------------------------------------------------------------
# 6. TabularAnalyst Tests
# ---------------------------------------------------------------------------


def test_tabular_analyst_query_and_sql_injection_guard(
    ingested_env: tuple[AppConfig, DatabaseManager, FoundryModelManager, IngestionPipeline],
) -> None:
    _cfg, db, mm, _pipeline = ingested_env
    analyst = TabularAnalyst(db=db, model_manager=mm)

    answer, sql_exec, rows = analyst.analyze(
        query="staj_takvimi CSV tablosundaki tüm görevleri ve satırları göster",
        collection_id="default",
    )
    assert sql_exec is not None
    assert "SELECT" in sql_exec.upper()
    assert rows is not None
    assert len(rows) == 5
    assert "staj_takvimi.csv" in answer

    # Destructive SQL must raise TabularQueryError
    with pytest.raises(TabularQueryError):
        analyst.execute_sql("DROP TABLE documents;")

    with pytest.raises(TabularQueryError):
        analyst.execute_sql_safely("DELETE FROM chunks;")


# ---------------------------------------------------------------------------
# 7. CitationVerifier Tests
# ---------------------------------------------------------------------------


def test_citation_verifier_valid_raw_content_and_invalid_index() -> None:
    verifier = CitationVerifier()
    rc1 = RetrievedChunk(
        chunk=_make_chunk(
            "ch_1",
            "[Belge: a.txt | Özet: ...] Asıl temiz içerik cümlesi.",
            source_file="a.txt",
            metadata={"raw_content": "Asıl temiz içerik cümlesi."},
        ),
        final_score=0.95,
    )
    rc2 = RetrievedChunk(
        chunk=_make_chunk("ch_2", "İkinci kaynak içeriği.", source_file="b.txt"),
        final_score=0.80,
    )

    ctx = verifier.build_numbered_context([rc1, rc2])
    assert "[1] (Kaynak: a.txt | Bölüm: Bölüm 1)" in ctx
    assert "Asıl temiz içerik cümlesi." in ctx
    assert "[Belge: a.txt" not in ctx

    answer = "Birinci bulgu [1] ve ikinci bulgu [2], ayrıca hayali kaynak [99]."
    citations, invalid_indices = verifier.verify_and_build_citations(answer, [rc1, rc2])

    assert invalid_indices == [99]
    valid = [c for c in citations if c.verified]
    invalid = [c for c in citations if not c.verified]
    assert [c.index for c in valid] == [1, 2]
    assert valid[0].snippet == "Asıl temiz içerik cümlesi."
    assert [c.index for c in invalid] == [99]


# ---------------------------------------------------------------------------
# 8. RAGOrchestrator End-to-End (5 Intents, Cache, Memory, Streaming)
# ---------------------------------------------------------------------------


def test_orchestrator_all_intents_cache_memory_and_streaming(
    ingested_env: tuple[AppConfig, DatabaseManager, FoundryModelManager, IngestionPipeline],
    tmp_path: Path,
) -> None:
    cfg, db, mm, pipeline = ingested_env
    cache = QueryCache(db=db, ttl_seconds=3600, max_entries=100)
    memory = ChatMemoryStore(db=db)
    orchestrator = RAGOrchestrator(
        config=cfg,
        db=db,
        model_manager=mm,
        cache=cache,
        memory=memory,
    )

    # A. DIRECT_CHAT
    direct = orchestrator.query(QueryRequest(query="Merhaba", use_cache=False))
    assert direct.intent == IntentType.DIRECT_CHAT
    assert direct.abstained is False
    assert len(direct.answer) > 0

    # B. CATALOG_QUERY
    catalog = orchestrator.query(
        QueryRequest(query="Hangi belgeler yüklü, listele", use_cache=False)
    )
    assert catalog.intent == IntentType.CATALOG_QUERY
    assert "foundry_local_info.txt" in catalog.answer
    assert "staj_rehberi.txt" in catalog.answer
    assert "staj_takvimi.csv" in catalog.answer

    # C. TABULAR_ANALYSIS
    tabular = orchestrator.query(
        QueryRequest(
            query="CSV tablosundaki satır sayısı ve görevler nelerdir?",
            use_cache=False,
        )
    )
    assert tabular.intent == IntentType.TABULAR_ANALYSIS
    assert tabular.sql_executed is not None
    assert tabular.tabular_result is not None and len(tabular.tabular_result) == 5

    # D. MULTI_DOC_SYNTHESIS
    synth = orchestrator.query(
        QueryRequest(
            query="Tüm belgeleri karşılaştır ve Foundry Local ile staj detaylarını sentezle",
            use_cache=False,
        )
    )
    assert synth.intent == IntentType.MULTI_DOC_SYNTHESIS
    assert len(synth.retrieved_chunks) >= 2
    distinct_docs = {rc.chunk.document_id for rc in synth.retrieved_chunks}
    assert len(distinct_docs) >= 2

    # E. QueryCache hit/miss + automatic invalidation on new document ingestion
    q_text = "Stajyerler haftalık toplantıyı ne zaman yapar?"
    first_resp = orchestrator.query(QueryRequest(query=q_text, use_cache=True))
    assert first_resp.trace.cache_hit is False
    assert first_resp.abstained is False

    second_resp = orchestrator.query(QueryRequest(query=q_text, use_cache=True))
    assert second_resp.trace.cache_hit is True
    assert second_resp.answer == first_resp.answer

    # Ingest a new document -> collection version increments -> cache auto-invalidates
    extra_doc = tmp_path / "yeni_not.txt"
    extra_doc.write_text("Yeni eklenen test belgesi içeriği.", encoding="utf-8")
    pipeline.ingest_file(extra_doc, collection_id="default")

    third_resp = orchestrator.query(QueryRequest(query=q_text, use_cache=True))
    assert third_resp.trace.cache_hit is False

    # F. ChatMemoryStore persistence + follow-up query rewriting
    session = memory.create_session(title="Test Oturumu", collection_id="default")
    turn1 = orchestrator.query(
        QueryRequest(
            query="Foundry Local nedir?",
            collection_id="default",
            session_id=session.id,
            use_cache=False,
        )
    )
    assert turn1.abstained is False
    msgs_after_1 = memory.get_messages(session.id)
    assert len(msgs_after_1) == 2
    assert msgs_after_1[0].role == ChatRole.USER
    assert msgs_after_1[1].role == ChatRole.ASSISTANT
    assert msgs_after_1[1].trace_id == turn1.trace.trace_id
    assert len(msgs_after_1[1].citations) == len(turn1.citations)

    turn2 = orchestrator.query(
        QueryRequest(
            query="Hangi donanımları destekliyor?",
            collection_id="default",
            session_id=session.id,
            use_cache=False,
        )
    )
    assert turn2.trace.rewritten_query is not None
    assert len(memory.get_messages(session.id)) == 4

    # G. Streaming API (query_stream)
    events = list(
        orchestrator.query_stream(
            QueryRequest(
                query="Final staj raporunun son teslim tarihi nedir?",
                collection_id="default",
                use_cache=False,
                stream=True,
            )
        )
    )
    event_types = [ev.event_type for ev in events]
    assert StreamEventType.STAGE_START in event_types
    assert StreamEventType.STAGE_END in event_types
    assert StreamEventType.TOKEN in event_types
    assert StreamEventType.CITATION in event_types
    assert StreamEventType.TRACE in event_types
    assert event_types[-1] == StreamEventType.DONE
    assert event_types.index(StreamEventType.TRACE) < event_types.index(StreamEventType.DONE)

    done_event = events[-1]
    assert isinstance(done_event.data, QueryResponse)
    assert done_event.data.abstained is False
    assert len(done_event.data.citations) >= 1
    assert StreamEventType.ERROR not in event_types
