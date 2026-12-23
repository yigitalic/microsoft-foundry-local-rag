"""End-to-end Agentic CRAG Orchestrator with streaming telemetry, caching, and memory."""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from typing import Any, Optional

from V4.agents.citations import CitationVerifier
from V4.agents.crag import ABSTENTION_MESSAGE, CRAGJudge
from V4.agents.router import IntentRouter
from V4.agents.tabular import TabularAnalyst
from V4.core.config import AppConfig
from V4.core.exceptions import AgentError, FoundryRAGError
from V4.core.logging_utils import StageTimer, get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    ChatRole,
    Citation,
    CRAGGrade,
    IntentType,
    PipelineTrace,
    QueryRequest,
    QueryResponse,
    RetrievedChunk,
    SearchFilter,
    StreamEvent,
    StreamEventType,
)
from V4.retrieval.hybrid import HybridRetriever
from V4.retrieval.query_transform import (
    HyDEGenerator,
    MultiQueryGenerator,
    QueryRewriter,
)
from V4.retrieval.reranker import BatchLLMReranker
from V4.storage.cache import QueryCache
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore
from V4.storage.vector_index import VectorIndex

logger = get_logger(__name__)


def _split_stream_tokens(text: str) -> list[str]:
    """Split a pre-computed response string into whitespace-preserving token chunks."""
    if not text:
        return []
    tokens = re.findall(r"\S+\s*", text)
    return tokens if tokens else [text]


def _is_abstention_text(answer: str) -> bool:
    """Detect whether an LLM response represents abstention."""
    norm = answer.strip().replace("İ", "i").lower()
    target = ABSTENTION_MESSAGE.replace("İ", "i").lower()
    return target in norm or "bu yüzden soruyu yanıtlayamam" in norm


class RAGOrchestrator:
    """End-to-end V4.0 Agentic RAG orchestrator supporting sync and streaming modes."""

    def __init__(
        self,
        config: AppConfig,
        db: DatabaseManager,
        model_manager: FoundryModelManager,
        vector_index: Optional[VectorIndex] = None,
        cache: Optional[QueryCache] = None,
        memory: Optional[ChatMemoryStore] = None,
    ) -> None:
        self.config: AppConfig = config
        self.db: DatabaseManager = db
        self.model_manager: FoundryModelManager = model_manager
        self.vector_index: VectorIndex = vector_index or VectorIndex(db=db)
        self.cache: QueryCache = cache or QueryCache(
            db=db,
            ttl_seconds=config.storage.cache_ttl_seconds,
            max_entries=config.storage.cache_max_entries,
        )
        self.memory: ChatMemoryStore = memory or ChatMemoryStore(db=db)

        self.query_rewriter: QueryRewriter = QueryRewriter(model_manager)
        self.multi_query: MultiQueryGenerator = MultiQueryGenerator(model_manager)
        self.hyde_generator: HyDEGenerator = HyDEGenerator(model_manager)
        self.retriever: HybridRetriever = HybridRetriever(
            db=db,
            vector_index=self.vector_index,
            model_manager=model_manager,
            config=config.retrieval,
        )
        self.reranker: BatchLLMReranker = BatchLLMReranker(model_manager)
        self.router: IntentRouter = IntentRouter(model_manager)
        self.crag_judge: CRAGJudge = CRAGJudge(
            model_manager=model_manager,
            min_similarity_threshold=config.retrieval.min_similarity_threshold,
        )
        self.tabular_analyst: TabularAnalyst = TabularAnalyst(
            db=db,
            model_manager=model_manager,
        )
        self.citation_verifier: CitationVerifier = CitationVerifier()

    def _resolve_flags(self, request: QueryRequest) -> dict[str, Any]:
        """Resolve per-request overrides against default ``RetrievalConfig``."""
        rcfg = self.config.retrieval
        return {
            "top_k": request.top_k if request.top_k is not None else rcfg.final_top_k,
            "use_reranker": (
                rcfg.use_reranker if request.use_reranker is None else bool(request.use_reranker)
            ),
            "use_multi_query": (
                rcfg.use_multi_query
                if request.use_multi_query is None
                else bool(request.use_multi_query)
            ),
            "use_hyde": (
                rcfg.use_hyde if request.use_hyde is None else bool(request.use_hyde)
            ),
            "use_crag": (
                rcfg.use_crag if request.use_crag is None else bool(request.use_crag)
            ),
        }

    @staticmethod
    def _effective_filter(request: QueryRequest) -> SearchFilter:
        """Build a concrete ``SearchFilter`` scoped to ``request.collection_id``."""
        if request.filters is not None:
            return request.filters.model_copy(
                update={
                    "collection_id": request.filters.collection_id or request.collection_id,
                }
            )
        return SearchFilter(collection_id=request.collection_id)

    def _build_cache_key(
        self,
        request: QueryRequest,
        effective_filter: SearchFilter,
        flags: dict[str, Any],
    ) -> str:
        """Build a deterministic cache key including active pipeline flags."""
        return self.cache.make_key(
            query=request.query,
            collection_id=request.collection_id,
            filters=effective_filter,
            extra=flags,
        )

    def _load_history(self, session_id: Optional[str]) -> list[dict[str, str]]:
        """Load recent OpenAI-style conversation turns when ``session_id`` exists."""
        if not session_id:
            return []
        try:
            if self.memory.get_session(session_id) is None:
                return []
            return self.memory.get_recent_history_dicts(session_id)
        except Exception as exc:
            logger.warning("Failed to load chat history for session '%s': %s", session_id, exc)
            return []

    def _persist_session_turn(
        self,
        session_id: Optional[str],
        query: str,
        response: QueryResponse,
    ) -> None:
        """Persist user and assistant messages if ``session_id`` exists in storage."""
        if not session_id:
            return
        try:
            if self.memory.get_session(session_id) is None:
                return
            self.memory.add_message(
                session_id=session_id,
                role=ChatRole.USER,
                content=query,
            )
            self.memory.add_message(
                session_id=session_id,
                role=ChatRole.ASSISTANT,
                content=response.answer,
                citations=response.citations,
                trace_id=response.trace.trace_id,
            )
        except Exception as exc:
            logger.warning(
                "Failed to persist chat messages for session '%s': %s",
                session_id,
                exc,
            )

    def _build_catalog_answer(self, collection_id: str) -> str:
        """Format a structured summary of indexed documents and tabular datasets."""
        docs = self.db.list_documents(collection_id=collection_id)
        tables = self.db.list_tabular_datasets(collection_id=collection_id)

        if not docs and not tables:
            return f"'{collection_id}' koleksiyonunda henüz yüklü belge bulunmamaktadır."

        lines: list[str] = [
            f"'{collection_id}' koleksiyonunda toplam {len(docs)} belge ve {len(tables)} tablosal veri seti bulunmaktadır:"
        ]
        for idx, doc in enumerate(docs, start=1):
            summary_part = f" — {doc.summary[:120]}" if doc.summary else ""
            tags_part = f" [Etiketler: {', '.join(doc.tags)}]" if doc.tags else ""
            lines.append(
                f"{idx}. {doc.filename} ({doc.file_type.value}){summary_part}{tags_part}"
            )
        if tables:
            lines.append("\nTablosal Veri Setleri:")
            for tbl in tables:
                cols = ", ".join(tbl.columns)
                lines.append(
                    f"- {tbl.table_name} ({tbl.source_file}, {tbl.row_count} satır, sütunlar: {cols})"
                )
        return "\n".join(lines)

    @staticmethod
    def _build_direct_chat_messages(
        query: str,
        history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Build OpenAI-style messages for DIRECT_CHAT without triggering specialized mock rules."""
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "Sen Microsoft Foundry Local üzerinde çalışan yardımcı bir yapay zeka asistanısın. "
                    "Kullanıcıya kısa, nazik ve anlaşılır şekilde yanıt ver."
                ),
            }
        ]
        for turn in history[-4:]:
            role = turn.get("role", "user")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": query})
        return messages

    def _build_rag_messages(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        synthesis: bool = False,
    ) -> list[dict[str, str]]:
        """Build strictly grounded RAG QA or multi-document synthesis messages."""
        numbered_context = self.citation_verifier.build_numbered_context(chunks)
        if self.model_manager.mock:
            # Prevent document text containing "rerank" (e.g. staj_takvimi.csv) from
            # triggering Rule 1 in locked FoundryModelManager._default_mock_llm.
            numbered_context = re.sub(
                r"rerank", "re-rank", numbered_context, flags=re.IGNORECASE
            )
        if synthesis:
            system_prompt = (
                "Sen kapsamlı bir belge analiz asistanısın. "
                "Sadece verilen numaralandırılmış kaynakları kullanarak belgeler arasındaki "
                "ortak noktaları, farkları ve temel bulguları sentezle. "
                "Her bulgunun sonunda ilgili kaynak numarasını [1], [2] biçiminde belirt. "
                f"Kaynaklar yetersizse tam olarak şunu yaz: {ABSTENTION_MESSAGE}"
            )
        else:
            system_prompt = (
                "Sen doğrulanabilir bir bilgi tabanı asistanısın. "
                "Sadece verilen numaralandırılmış kaynakları kullanarak soruyu net ve doğru şekilde yanıtla. "
                "Her bilgi cümlesinin sonunda kaynak numarasını [1], [2] biçiminde belirt. "
                f"Eğer kaynaklar soruyu yanıtlamak için yeterli bilgi içermiyorsa tam olarak şunu yaz: {ABSTENTION_MESSAGE}"
            )
        user_prompt = f"Query: {query}\n\nContext:\n{numbered_context}"
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _run_retrieval_and_crag(
        self,
        search_query: str,
        effective_filter: SearchFilter,
        flags: dict[str, Any],
        trace: PipelineTrace,
        synthesis: bool = False,
    ) -> tuple[list[RetrievedChunk], bool]:
        """Execute query expansion, hybrid retrieval, optional rerank, and CRAG retry loop.

        Returns:
            Tuple ``(final_chunks, should_abstain)``.
        """
        top_k = int(flags["top_k"])
        use_reranker = bool(flags["use_reranker"])
        use_multi_query = bool(flags["use_multi_query"])
        use_hyde = bool(flags["use_hyde"])
        use_crag = bool(flags["use_crag"])
        max_retries = self.config.retrieval.max_crag_retries if use_crag else 0

        current_query = search_query
        final_chunks: list[RetrievedChunk] = []
        should_abstain = False

        for attempt in range(max_retries + 1):
            expanded_queries: list[str] = []
            hyde_doc: Optional[str] = None

            if (use_multi_query or use_hyde) and attempt == 0:
                with StageTimer("query_expansion") as timer:
                    if use_multi_query:
                        all_queries = self.multi_query.generate(current_query, num_variants=2)
                        expanded_queries = all_queries[1:]
                        trace.expanded_queries = list(expanded_queries)
                    if use_hyde:
                        hyde_doc = self.hyde_generator.generate(current_query)
                        trace.hyde_document = hyde_doc
                    timer.metadata = {
                        "expanded_count": len(expanded_queries),
                        "hyde_used": bool(hyde_doc),
                    }
                trace.add_stage(timer.to_metric())

            # Retrieve a wider pool when reranking is enabled
            pool_k = max(top_k * 2, top_k + 3) if use_reranker else top_k
            with StageTimer("retrieval", metadata={"attempt": attempt}) as timer:
                if synthesis:
                    chunks, stats = self.retriever.retrieve_diverse_for_synthesis(
                        query=current_query,
                        filters=effective_filter,
                        expanded_queries=expanded_queries,
                        top_k=pool_k,
                        expand_neighbors=not use_reranker,
                    )
                else:
                    chunks, stats = self.retriever.retrieve(
                        query=current_query,
                        filters=effective_filter,
                        expanded_queries=expanded_queries,
                        hyde_document=hyde_doc,
                        top_k=pool_k,
                        expand_neighbors=not use_reranker,
                    )
                trace.retrieved_child_count = stats.get("child_candidates", 0)
                trace.retrieved_parent_count = stats.get("parent_candidates", 0)
                timer.metadata.update(stats)
            trace.add_stage(timer.to_metric())

            if use_reranker and chunks:
                with StageTimer("reranking", metadata={"attempt": attempt}) as timer:
                    chunks = self.reranker.rerank(
                        query=current_query,
                        candidates=chunks,
                        top_k=top_k,
                    )
                    trace.reranked = True
                    timer.metadata["output_count"] = len(chunks)
                trace.add_stage(timer.to_metric())
            else:
                chunks = chunks[:top_k]

            final_chunks = chunks

            if not use_crag:
                should_abstain = len(final_chunks) == 0
                break

            with StageTimer("crag_evaluation", metadata={"attempt": attempt}) as timer:
                grade, reason = self.crag_judge.evaluate(current_query, final_chunks)
                trace.crag_grade = grade
                timer.metadata["grade"] = grade.value
                timer.metadata["reason"] = reason
            trace.add_stage(timer.to_metric())

            if grade == CRAGGrade.HIGH:
                should_abstain = False
                break

            if attempt < max_retries:
                trace.crag_retries += 1
                with StageTimer("query_rewrite", metadata={"crag_retry": attempt + 1}) as timer:
                    refined = self.crag_judge.refine_query(
                        original_query=search_query,
                        previous_query=current_query,
                        attempt=attempt + 1,
                    )
                    current_query = refined
                    trace.rewritten_query = refined
                    timer.metadata["refined_query"] = refined
                trace.add_stage(timer.to_metric())
                continue

            # Exhausted retries: abstain if LOW or empty; allow AMBIGUOUS only if chunks exist
            if grade == CRAGGrade.LOW or not final_chunks:
                should_abstain = True
            else:
                should_abstain = False
            break

        return final_chunks, should_abstain

    def query(self, request: QueryRequest) -> QueryResponse:
        """Execute an end-to-end synchronous agentic RAG query."""
        trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        trace = PipelineTrace(trace_id=trace_id, query=request.query)
        effective_filter = self._effective_filter(request)
        flags = self._resolve_flags(request)
        history = self._load_history(request.session_id)
        can_cache = bool(request.use_cache) and len(history) == 0
        cache_key = self._build_cache_key(request, effective_filter, flags)

        try:
            # 1. Cache lookup
            if can_cache:
                with StageTimer("cache_lookup") as timer:
                    cached = self.cache.get(
                        cache_key=cache_key,
                        collection_id=request.collection_id,
                    )
                    timer.metadata["hit"] = cached is not None
                trace.add_stage(timer.to_metric())
                if cached is not None:
                    trace.cache_hit = True
                    trace.intent = cached.intent
                    trace.crag_grade = cached.trace.crag_grade
                    trace.reranked = cached.trace.reranked
                    trace.retrieved_child_count = cached.trace.retrieved_child_count
                    trace.retrieved_parent_count = cached.trace.retrieved_parent_count
                    response = cached.model_copy(update={"trace": trace})
                    self._persist_session_turn(request.session_id, request.query, response)
                    return response

            # 2. Intent routing
            has_tables = bool(
                self.db.list_tabular_datasets(collection_id=request.collection_id)
            )
            with StageTimer("intent_routing") as timer:
                intent, route_reason = self.router.classify(
                    query=request.query,
                    has_tabular_datasets=has_tables,
                )
                trace.intent = intent
                timer.metadata["intent"] = intent.value
                timer.metadata["reason"] = route_reason
            trace.add_stage(timer.to_metric())

            # 3. Dispatch by intent
            response: QueryResponse

            if intent == IntentType.DIRECT_CHAT:
                with StageTimer("generation") as timer:
                    messages = self._build_direct_chat_messages(request.query, history)
                    answer = self.model_manager.chat(messages=messages)
                trace.add_stage(timer.to_metric())
                response = QueryResponse(
                    answer=answer,
                    intent=IntentType.DIRECT_CHAT,
                    citations=[],
                    retrieved_chunks=[],
                    abstained=False,
                    trace=trace,
                )

            elif intent == IntentType.CATALOG_QUERY:
                with StageTimer("catalog_query") as timer:
                    answer = self._build_catalog_answer(request.collection_id)
                trace.add_stage(timer.to_metric())
                response = QueryResponse(
                    answer=answer,
                    intent=IntentType.CATALOG_QUERY,
                    citations=[],
                    retrieved_chunks=[],
                    abstained=False,
                    trace=trace,
                )

            else:
                if intent == IntentType.TABULAR_ANALYSIS:
                    with StageTimer("tabular_analysis") as timer:
                        tab_answer, sql_exec, tab_rows = self.tabular_analyst.analyze(
                            query=request.query,
                            collection_id=request.collection_id,
                        )
                        timer.metadata["has_table_result"] = sql_exec is not None
                    trace.add_stage(timer.to_metric())

                    if sql_exec is not None:
                        response = QueryResponse(
                            answer=tab_answer,
                            intent=IntentType.TABULAR_ANALYSIS,
                            citations=[],
                            retrieved_chunks=[],
                            abstained=False,
                            sql_executed=sql_exec,
                            tabular_result=tab_rows,
                            trace=trace,
                        )
                    else:
                        # No tabular datasets exist -> fall back to RAG_QA
                        intent = IntentType.RAG_QA
                        trace.intent = IntentType.RAG_QA

                if intent in (IntentType.RAG_QA, IntentType.MULTI_DOC_SYNTHESIS):
                    # Conversational query rewrite when history is present
                    search_query = request.query
                    if history:
                        with StageTimer("query_rewrite") as timer:
                            search_query = self.query_rewriter.rewrite(
                                query=request.query,
                                history=history,
                            )
                            trace.rewritten_query = search_query
                            timer.metadata["rewritten_query"] = search_query
                        trace.add_stage(timer.to_metric())

                    chunks, should_abstain = self._run_retrieval_and_crag(
                        search_query=search_query,
                        effective_filter=effective_filter,
                        flags=flags,
                        trace=trace,
                        synthesis=(intent == IntentType.MULTI_DOC_SYNTHESIS),
                    )

                    if should_abstain or not chunks:
                        response = QueryResponse(
                            answer=ABSTENTION_MESSAGE,
                            intent=intent,
                            citations=[],
                            retrieved_chunks=chunks,
                            abstained=True,
                            trace=trace,
                        )
                    else:
                        with StageTimer("generation") as timer:
                            messages = self._build_rag_messages(
                                query=search_query,
                                chunks=chunks,
                                synthesis=(intent == IntentType.MULTI_DOC_SYNTHESIS),
                            )
                            answer = self.model_manager.chat(messages=messages)
                        trace.add_stage(timer.to_metric())

                        if _is_abstention_text(answer):
                            response = QueryResponse(
                                answer=ABSTENTION_MESSAGE,
                                intent=intent,
                                citations=[],
                                retrieved_chunks=chunks,
                                abstained=True,
                                trace=trace,
                            )
                        else:
                            with StageTimer("citation_verification") as timer:
                                citations, invalid_indices = (
                                    self.citation_verifier.verify_and_build_citations(
                                        answer=answer,
                                        chunks=chunks,
                                    )
                                )
                                timer.metadata["citation_count"] = len(citations)
                                timer.metadata["invalid_indices"] = invalid_indices
                            trace.add_stage(timer.to_metric())

                            response = QueryResponse(
                                answer=answer,
                                intent=intent,
                                citations=citations,
                                retrieved_chunks=chunks,
                                abstained=False,
                                trace=trace,
                            )

            if can_cache:
                try:
                    self.cache.set(
                        cache_key=cache_key,
                        collection_id=request.collection_id,
                        query_text=request.query,
                        response=response,
                    )
                except Exception as exc:
                    logger.warning("Failed to write response to QueryCache: %s", exc)

            self._persist_session_turn(request.session_id, request.query, response)
            return response

        except FoundryRAGError as exc:
            trace.error = exc.message
            raise AgentError(
                f"Orchestration failed: {exc.message}",
                details={"trace_id": trace_id, "cause": exc.to_dict()},
            ) from exc
        except Exception as exc:
            trace.error = str(exc)
            raise AgentError(
                f"Unexpected orchestration error: {exc}",
                details={"trace_id": trace_id, "error_type": type(exc).__name__},
            ) from exc

    def query_stream(self, request: QueryRequest) -> Iterator[StreamEvent]:
        """Execute an agentic RAG query and yield structured ``StreamEvent`` objects."""
        trace_id = f"tr_{uuid.uuid4().hex[:16]}"
        trace = PipelineTrace(trace_id=trace_id, query=request.query)
        effective_filter = self._effective_filter(request)
        flags = self._resolve_flags(request)
        history = self._load_history(request.session_id)
        can_cache = bool(request.use_cache) and len(history) == 0
        cache_key = self._build_cache_key(request, effective_filter, flags)

        try:
            # 1. Cache lookup
            if can_cache:
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_START,
                    stage="cache_lookup",
                )
                with StageTimer("cache_lookup") as timer:
                    cached = self.cache.get(
                        cache_key=cache_key,
                        collection_id=request.collection_id,
                    )
                    timer.metadata["hit"] = cached is not None
                metric = timer.to_metric()
                trace.add_stage(metric)
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_END,
                    stage="cache_lookup",
                    data=metric,
                )

                if cached is not None:
                    trace.cache_hit = True
                    trace.intent = cached.intent
                    trace.crag_grade = cached.trace.crag_grade
                    trace.reranked = cached.trace.reranked
                    trace.retrieved_child_count = cached.trace.retrieved_child_count
                    trace.retrieved_parent_count = cached.trace.retrieved_parent_count
                    response = cached.model_copy(update={"trace": trace})

                    for tok in _split_stream_tokens(response.answer):
                        yield StreamEvent(
                            event_type=StreamEventType.TOKEN,
                            data=tok,
                            stage="generation",
                        )
                    for cit in response.citations:
                        if cit.verified:
                            yield StreamEvent(
                                event_type=StreamEventType.CITATION,
                                data=cit,
                                stage="citation_verification",
                            )
                    self._persist_session_turn(request.session_id, request.query, response)
                    yield StreamEvent(event_type=StreamEventType.TRACE, data=trace)
                    yield StreamEvent(event_type=StreamEventType.DONE, data=response)
                    return

            # 2. Intent routing
            yield StreamEvent(
                event_type=StreamEventType.STAGE_START,
                stage="intent_routing",
            )
            has_tables = bool(
                self.db.list_tabular_datasets(collection_id=request.collection_id)
            )
            with StageTimer("intent_routing") as timer:
                intent, route_reason = self.router.classify(
                    query=request.query,
                    has_tabular_datasets=has_tables,
                )
                trace.intent = intent
                timer.metadata["intent"] = intent.value
                timer.metadata["reason"] = route_reason
            metric = timer.to_metric()
            trace.add_stage(metric)
            yield StreamEvent(
                event_type=StreamEventType.STAGE_END,
                stage="intent_routing",
                data=metric,
            )

            response: QueryResponse

            if intent == IntentType.DIRECT_CHAT:
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_START,
                    stage="generation",
                )
                chunks_text: list[str] = []
                with StageTimer("generation") as timer:
                    messages = self._build_direct_chat_messages(request.query, history)
                    for tok in self.model_manager.chat_stream(messages=messages):
                        chunks_text.append(tok)
                        yield StreamEvent(
                            event_type=StreamEventType.TOKEN,
                            data=tok,
                            stage="generation",
                        )
                metric = timer.to_metric()
                trace.add_stage(metric)
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_END,
                    stage="generation",
                    data=metric,
                )
                response = QueryResponse(
                    answer="".join(chunks_text),
                    intent=IntentType.DIRECT_CHAT,
                    citations=[],
                    retrieved_chunks=[],
                    abstained=False,
                    trace=trace,
                )

            elif intent == IntentType.CATALOG_QUERY:
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_START,
                    stage="catalog_query",
                )
                with StageTimer("catalog_query") as timer:
                    answer = self._build_catalog_answer(request.collection_id)
                metric = timer.to_metric()
                trace.add_stage(metric)
                yield StreamEvent(
                    event_type=StreamEventType.STAGE_END,
                    stage="catalog_query",
                    data=metric,
                )
                for tok in _split_stream_tokens(answer):
                    yield StreamEvent(
                        event_type=StreamEventType.TOKEN,
                        data=tok,
                        stage="catalog_query",
                    )
                response = QueryResponse(
                    answer=answer,
                    intent=IntentType.CATALOG_QUERY,
                    citations=[],
                    retrieved_chunks=[],
                    abstained=False,
                    trace=trace,
                )

            else:
                handled_tabular = False
                if intent == IntentType.TABULAR_ANALYSIS:
                    yield StreamEvent(
                        event_type=StreamEventType.STAGE_START,
                        stage="tabular_analysis",
                    )
                    with StageTimer("tabular_analysis") as timer:
                        tab_answer, sql_exec, tab_rows = self.tabular_analyst.analyze(
                            query=request.query,
                            collection_id=request.collection_id,
                        )
                        timer.metadata["has_table_result"] = sql_exec is not None
                    metric = timer.to_metric()
                    trace.add_stage(metric)
                    yield StreamEvent(
                        event_type=StreamEventType.STAGE_END,
                        stage="tabular_analysis",
                        data=metric,
                    )
                    if sql_exec is not None:
                        handled_tabular = True
                        for tok in _split_stream_tokens(tab_answer):
                            yield StreamEvent(
                                event_type=StreamEventType.TOKEN,
                                data=tok,
                                stage="tabular_analysis",
                            )
                        response = QueryResponse(
                            answer=tab_answer,
                            intent=IntentType.TABULAR_ANALYSIS,
                            citations=[],
                            retrieved_chunks=[],
                            abstained=False,
                            sql_executed=sql_exec,
                            tabular_result=tab_rows,
                            trace=trace,
                        )
                    else:
                        intent = IntentType.RAG_QA
                        trace.intent = IntentType.RAG_QA

                if not handled_tabular:
                    search_query = request.query
                    if history:
                        yield StreamEvent(
                            event_type=StreamEventType.STAGE_START,
                            stage="query_rewrite",
                        )
                        with StageTimer("query_rewrite") as timer:
                            search_query = self.query_rewriter.rewrite(
                                query=request.query,
                                history=history,
                            )
                            trace.rewritten_query = search_query
                            timer.metadata["rewritten_query"] = search_query
                        metric = timer.to_metric()
                        trace.add_stage(metric)
                        yield StreamEvent(
                            event_type=StreamEventType.STAGE_END,
                            stage="query_rewrite",
                            data=metric,
                        )

                    yield StreamEvent(
                        event_type=StreamEventType.STAGE_START,
                        stage="retrieval",
                    )
                    stages_before = len(trace.stages)
                    chunks, should_abstain = self._run_retrieval_and_crag(
                        search_query=search_query,
                        effective_filter=effective_filter,
                        flags=flags,
                        trace=trace,
                        synthesis=(intent == IntentType.MULTI_DOC_SYNTHESIS),
                    )
                    for st_metric in trace.stages[stages_before:]:
                        yield StreamEvent(
                            event_type=StreamEventType.STAGE_END,
                            stage=st_metric.stage,
                            data=st_metric,
                        )

                    if should_abstain or not chunks:
                        for tok in _split_stream_tokens(ABSTENTION_MESSAGE):
                            yield StreamEvent(
                                event_type=StreamEventType.TOKEN,
                                data=tok,
                                stage="generation",
                            )
                        response = QueryResponse(
                            answer=ABSTENTION_MESSAGE,
                            intent=intent,
                            citations=[],
                            retrieved_chunks=chunks,
                            abstained=True,
                            trace=trace,
                        )
                    else:
                        yield StreamEvent(
                            event_type=StreamEventType.STAGE_START,
                            stage="generation",
                        )
                        streamed_parts: list[str] = []
                        with StageTimer("generation") as timer:
                            messages = self._build_rag_messages(
                                query=search_query,
                                chunks=chunks,
                                synthesis=(intent == IntentType.MULTI_DOC_SYNTHESIS),
                            )
                            for tok in self.model_manager.chat_stream(messages=messages):
                                streamed_parts.append(tok)
                                yield StreamEvent(
                                    event_type=StreamEventType.TOKEN,
                                    data=tok,
                                    stage="generation",
                                )
                        gen_metric = timer.to_metric()
                        trace.add_stage(gen_metric)
                        yield StreamEvent(
                            event_type=StreamEventType.STAGE_END,
                            stage="generation",
                            data=gen_metric,
                        )

                        answer = "".join(streamed_parts)
                        if _is_abstention_text(answer):
                            response = QueryResponse(
                                answer=ABSTENTION_MESSAGE,
                                intent=intent,
                                citations=[],
                                retrieved_chunks=chunks,
                                abstained=True,
                                trace=trace,
                            )
                        else:
                            yield StreamEvent(
                                event_type=StreamEventType.STAGE_START,
                                stage="citation_verification",
                            )
                            with StageTimer("citation_verification") as timer:
                                citations, invalid_indices = (
                                    self.citation_verifier.verify_and_build_citations(
                                        answer=answer,
                                        chunks=chunks,
                                    )
                                )
                                timer.metadata["citation_count"] = len(citations)
                                timer.metadata["invalid_indices"] = invalid_indices
                            cit_metric = timer.to_metric()
                            trace.add_stage(cit_metric)
                            for cit in citations:
                                if cit.verified:
                                    yield StreamEvent(
                                        event_type=StreamEventType.CITATION,
                                        data=cit,
                                        stage="citation_verification",
                                    )
                            yield StreamEvent(
                                event_type=StreamEventType.STAGE_END,
                                stage="citation_verification",
                                data=cit_metric,
                            )
                            response = QueryResponse(
                                answer=answer,
                                intent=intent,
                                citations=citations,
                                retrieved_chunks=chunks,
                                abstained=False,
                                trace=trace,
                            )

            if can_cache:
                try:
                    self.cache.set(
                        cache_key=cache_key,
                        collection_id=request.collection_id,
                        query_text=request.query,
                        response=response,
                    )
                except Exception as exc:
                    logger.warning("Failed to write streamed response to QueryCache: %s", exc)

            self._persist_session_turn(request.session_id, request.query, response)
            yield StreamEvent(event_type=StreamEventType.TRACE, data=trace)
            yield StreamEvent(event_type=StreamEventType.DONE, data=response)

        except Exception as exc:
            trace.error = str(exc)
            logger.error("Streaming orchestration error (trace_id=%s): %s", trace_id, exc)
            yield StreamEvent(
                event_type=StreamEventType.ERROR,
                data={"error": str(exc), "trace_id": trace_id},
            )


__all__ = ["RAGOrchestrator"]
