"""Streamlit Studio for Microsoft Foundry Local RAG V4.0.

Launch with:
    streamlit run V4/ui/app_streamlit.py

Note:
    Importing this module is guaranteed to have zero Streamlit runtime side
    effects so unit tests can safely import and test pure helper functions.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
import sys
from typing import Any, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from V4.agents.orchestrator import RAGOrchestrator
from V4.core.config import AppConfig, load_config
from V4.core.exceptions import FoundryRAGError, SecurityError
from V4.core.logging_utils import get_hardware_status, get_logger, setup_logging
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    Citation,
    EvalRunSummary,
    FileType,
    PipelineTrace,
    QueryRequest,
    QueryResponse,
    SearchFilter,
    StreamEventType,
)
from V4.eval.evaluator import RAGEvaluator
from V4.ingestion.pipeline import IngestionPipeline
from V4.storage.database import DatabaseManager
from V4.storage.memory import ChatMemoryStore
from V4.storage.migrator import migrate_v3_to_v4

logger = get_logger(__name__)

_SAFE_UPLOAD_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def format_citation_badge(citation: Citation) -> str:
    """Format a ``Citation`` into a compact human-readable badge string.

    Includes index, source filename, optional section/page/line location,
    relevance score, and an explicit warning tag when ``verified`` is False.
    """
    loc_parts: list[str] = []
    if citation.section_path:
        loc_parts.append(citation.section_path)
    if citation.page_number is not None:
        loc_parts.append(f"s.{citation.page_number}")
    if citation.line_start is not None:
        end_line = citation.line_end if citation.line_end is not None else citation.line_start
        loc_parts.append(f"satır {citation.line_start}-{end_line}")

    loc_suffix = f" ({', '.join(loc_parts)})" if loc_parts else ""
    status_tag = "Doğrulandı" if citation.verified else "UYARI: Doğrulanmadı"
    return (
        f"[{citation.index}] {citation.source_file}{loc_suffix} | "
        f"Skor: {citation.score:.3f} | {status_tag}"
    )


def summarize_trace_rows(trace: PipelineTrace) -> list[dict[str, Any]]:
    """Convert ``PipelineTrace.stages`` into tabular row dicts for X-Ray display."""
    rows: list[dict[str, Any]] = []
    for stage in trace.stages:
        rows.append(
            {
                "stage": stage.stage,
                "duration_ms": round(float(stage.duration_ms), 3),
                "status": stage.status,
                "metadata": json.dumps(stage.metadata, ensure_ascii=False, default=str)
                if stage.metadata
                else "",
            }
        )
    return rows


def _sanitize_upload_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal."""
    base = Path(filename).name
    cleaned = _SAFE_UPLOAD_NAME_RE.sub("_", base).strip("._")
    return cleaned or "uploaded_document.txt"


def _default_mock_mode_from_env() -> bool:
    """Read initial mock mode preference from environment variable if present."""
    raw = os.environ.get("FOUNDRY_RAG_MODELS__MOCK_MODE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _build_services(mock_mode: bool, db_path: Optional[str] = None) -> dict[str, Any]:
    """Instantiate V4 application services cleanly through public constructors."""
    overrides: dict[str, Any] = {"models": {"mock_mode": bool(mock_mode)}}
    if db_path:
        overrides["storage"] = {"db_path": db_path}

    default_yaml = Path("V4/config.yaml")
    yaml_path: Optional[Path] = default_yaml if default_yaml.is_file() else None
    cfg: AppConfig = load_config(yaml_path=yaml_path, overrides=overrides)
    setup_logging(cfg.logging)

    db = DatabaseManager(cfg.storage)
    mm = FoundryModelManager(config=cfg.models, mock=bool(mock_mode))
    memory = ChatMemoryStore(db=db)
    pipeline = IngestionPipeline(db=db, model_manager=mm, config=cfg.ingestion)
    orchestrator = RAGOrchestrator(
        config=cfg,
        db=db,
        model_manager=mm,
        memory=memory,
    )
    evaluator = RAGEvaluator(orchestrator=orchestrator, model_manager=mm)

    return {
        "config": cfg,
        "db": db,
        "model_manager": mm,
        "memory": memory,
        "pipeline": pipeline,
        "orchestrator": orchestrator,
        "evaluator": evaluator,
    }


def _render_trace_xray(st: Any, trace: PipelineTrace) -> None:
    """Render an expandable PipelineTrace X-Ray telemetry panel."""
    with st.expander(
        f"PipelineTrace X-Ray Paneli (Trace: {trace.trace_id} | {trace.total_duration_ms:.1f} ms)",
        expanded=False,
    ):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Intent", trace.intent.value if trace.intent else "N/A")
        col2.metric("CRAG Grade", trace.crag_grade.value if trace.crag_grade else "N/A")
        col3.metric("CRAG Retries", trace.crag_retries)
        col4.metric("Cache Hit", "Evet" if trace.cache_hit else "Hayır")

        col5, col6, col7 = st.columns(3)
        col5.metric("Child Chunks", trace.retrieved_child_count)
        col6.metric("Parent Chunks", trace.retrieved_parent_count)
        col7.metric("Reranked", "Evet" if trace.reranked else "Hayır")

        if trace.rewritten_query:
            st.markdown(f"**Yeniden Yazılan Sorgu:** `{trace.rewritten_query}`")
        if trace.expanded_queries:
            st.markdown("**Genişletilmiş Sorgular (Multi-Query):**")
            for q in trace.expanded_queries:
                st.markdown(f"- {q}")
        if trace.hyde_document:
            st.markdown("**HyDE Varsayımsal Belge:**")
            st.info(trace.hyde_document)

        rows = summarize_trace_rows(trace)
        if rows:
            st.markdown("**Aşama Bazlı Süreler (ms):**")
            st.dataframe(rows, use_container_width=True)
            chart_data = {row["stage"]: row["duration_ms"] for row in rows}
            st.bar_chart(chart_data)


def _render_citations(st: Any, citations: list[Citation]) -> None:
    """Render verified and unverified citation cards."""
    if not citations:
        return
    st.markdown("**Kaynak Atıfları:**")
    for cit in citations:
        badge = format_citation_badge(cit)
        if cit.verified:
            with st.expander(badge, expanded=False):
                st.write(cit.snippet or "(Özet metin bulunmuyor)")
        else:
            st.warning(badge)


def render_app() -> None:
    """Render the full Microsoft Foundry Local RAG V4.0 Streamlit Studio."""
    import streamlit as st

    st.set_page_config(
        page_title="Foundry Local RAG V4.0 Studio",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    @st.cache_resource(show_spinner=False)
    def _get_cached_services(mock_mode: bool) -> dict[str, Any]:
        return _build_services(mock_mode=mock_mode)

    # ------------------------------------------------------------------
    # Sidebar: System, Collections, Sessions, Retrieval Parameters
    # ------------------------------------------------------------------
    with st.sidebar:
        st.title("Foundry RAG V4.0")
        st.caption("Local-First Agentic CRAG Studio")

        mock_mode = st.toggle(
            "Çevrimdışı Mock Modu",
            value=_default_mock_mode_from_env(),
            help="Foundry Local servisi olmadan deterministik mock modellerle çalışır.",
        )

        services = _get_cached_services(mock_mode=mock_mode)
        cfg: AppConfig = services["config"]
        db: DatabaseManager = services["db"]
        mm: FoundryModelManager = services["model_manager"]
        memory: ChatMemoryStore = services["memory"]
        pipeline: IngestionPipeline = services["pipeline"]
        orchestrator: RAGOrchestrator = services["orchestrator"]
        evaluator: RAGEvaluator = services["evaluator"]

        # Hardware & Model Status
        st.divider()
        st.subheader("Sistem & Donanım")
        hw = get_hardware_status(low_memory_mode=cfg.models.low_memory_mode)
        st.caption(
            f"CPU: {hw.cpu_percent:.1f}% | RAM: {hw.ram_available_gb:.1f}/{hw.ram_total_gb:.1f} GB boş"
        )
        st.caption(
            f"Low-Memory Mode: {'Aktif' if hw.low_memory_mode else 'Pasif'}"
        )

        model_status = mm.get_model_status()
        for kind, info in model_status.items():
            state_label = "Yüklü" if info.loaded else "Boşta"
            st.caption(f"{kind.value.upper()}: `{info.alias}` ({state_label})")

        if st.button("Modelleri Boşalt", use_container_width=True):
            mm.unload_all()
            st.success("Tüm modeller bellekten boşaltıldı.")

        # Collections
        st.divider()
        st.subheader("Koleksiyonlar")
        collections = db.list_collections()
        collection_ids = [c.id for c in collections] or ["default"]
        selected_collection = st.selectbox(
            "Aktif Koleksiyon",
            options=collection_ids,
            index=0,
        )

        with st.expander("Yeni Koleksiyon Oluştur", expanded=False):
            new_col_name = st.text_input("Koleksiyon Adı", key="new_col_name")
            new_col_desc = st.text_input("Açıklama", key="new_col_desc")
            if st.button("Oluştur", key="btn_create_col", use_container_width=True):
                if new_col_name.strip():
                    try:
                        created = db.create_collection(
                            name=new_col_name.strip(),
                            description=new_col_desc.strip(),
                        )
                        st.success(f"Oluşturuldu: {created.id}")
                        st.rerun()
                    except FoundryRAGError as exc:
                        st.error(exc.message)
                else:
                    st.warning("Koleksiyon adı boş olamaz.")

        # Chat Sessions
        st.divider()
        st.subheader("Sohbet Oturumları")
        sessions = memory.list_sessions(collection_id=selected_collection)
        if not sessions:
            default_sess = memory.create_session(
                title="Yeni Sohbet",
                collection_id=selected_collection,
            )
            sessions = [default_sess]

        session_map = {s.id: f"{s.title} ({s.message_count})" for s in sessions}
        if (
            "active_session_id" not in st.session_state
            or st.session_state["active_session_id"] not in session_map
        ):
            st.session_state["active_session_id"] = sessions[0].id

        selected_session_id = st.selectbox(
            "Aktif Oturum",
            options=list(session_map.keys()),
            format_func=lambda sid: session_map[sid],
            key="active_session_id",
        )

        s_col1, s_col2 = st.columns(2)
        if s_col1.button("Yeni Sohbet", use_container_width=True):
            created_sess = memory.create_session(
                title=f"Sohbet {len(sessions) + 1}",
                collection_id=selected_collection,
            )
            st.session_state["active_session_id"] = created_sess.id
            st.rerun()
        if s_col2.button("Oturumu Sil", use_container_width=True):
            memory.delete_session(selected_session_id)
            st.session_state.pop("active_session_id", None)
            st.rerun()

        # Retrieval Parameters
        st.divider()
        st.subheader("Arama Parametreleri")
        top_k = st.slider("Top-K Sonuç", min_value=1, max_value=12, value=cfg.retrieval.final_top_k)
        selected_file_types = st.multiselect(
            "Dosya Türü Filtresi",
            options=[ft.value for ft in FileType],
            default=[],
        )
        use_reranker = st.checkbox("LLM Reranker", value=cfg.retrieval.use_reranker)
        use_multi_query = st.checkbox("Multi-Query Expansion", value=cfg.retrieval.use_multi_query)
        use_hyde = st.checkbox("HyDE Retrieval", value=cfg.retrieval.use_hyde)
        use_crag = st.checkbox("CRAG Doğrulama", value=cfg.retrieval.use_crag)
        use_cache = st.checkbox("Sorgu Önbelleği (Cache)", value=True)

    # ------------------------------------------------------------------
    # Main Studio Tabs
    # ------------------------------------------------------------------
    tab_chat, tab_kb, tab_health, tab_eval = st.tabs(
        [
            "Sohbet & X-Ray Stüdyosu",
            "Bilgi Tabanı & Veri Yükleme",
            "Analitik & Sistem Sağlığı",
            "Sistem Değerlendirme (Benchmark)",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Chat & X-Ray Studio
    # ------------------------------------------------------------------
    with tab_chat:
        st.header("Sohbet & PipelineTrace X-Ray Stüdyosu")

        stored_messages = memory.get_messages(selected_session_id)
        for msg in stored_messages:
            with st.chat_message(msg.role.value):
                st.markdown(msg.content)
                if msg.citations:
                    _render_citations(st, msg.citations)

        user_prompt = st.chat_input("Belgeleriniz veya tablolarınız hakkında bir soru sorun...")
        if user_prompt:
            with st.chat_message("user"):
                st.markdown(user_prompt)

            search_filter: Optional[SearchFilter] = None
            if selected_file_types:
                search_filter = SearchFilter(
                    collection_id=selected_collection,
                    file_types=[FileType(ft) for ft in selected_file_types],
                )

            req = QueryRequest(
                query=user_prompt,
                collection_id=selected_collection,
                session_id=selected_session_id,
                top_k=top_k,
                filters=search_filter,
                use_reranker=use_reranker,
                use_multi_query=use_multi_query,
                use_hyde=use_hyde,
                use_crag=use_crag,
                use_cache=use_cache,
                stream=True,
            )

            with st.chat_message("assistant"):
                stage_placeholder = st.empty()
                answer_placeholder = st.empty()
                accumulated_text = ""
                final_response: Optional[QueryResponse] = None

                for event in orchestrator.query_stream(req):
                    if event.event_type == StreamEventType.STAGE_START:
                        stage_placeholder.info(f"Aşama çalışıyor: `{event.stage}`...")
                    elif event.event_type == StreamEventType.TOKEN:
                        accumulated_text += str(event.data or "")
                        answer_placeholder.markdown(accumulated_text + "▌")
                    elif event.event_type == StreamEventType.DONE:
                        if isinstance(event.data, QueryResponse):
                            final_response = event.data
                        elif isinstance(event.data, dict):
                            final_response = QueryResponse.model_validate(event.data)
                    elif event.event_type == StreamEventType.ERROR:
                        st.error(f"Akış hatası: {event.data}")

                stage_placeholder.empty()
                if final_response is not None:
                    answer_placeholder.markdown(final_response.answer)
                    if final_response.abstained:
                        st.warning("Model, getirilen kaynaklar yetersiz olduğu için çekimser kaldı (Abstained).")
                    if final_response.citations:
                        _render_citations(st, final_response.citations)
                    if final_response.sql_executed:
                        st.markdown("**Çalıştırılan Salt-Okunur SQL:**")
                        st.code(final_response.sql_executed, language="sql")
                    if final_response.tabular_result:
                        st.markdown("**Tablosal Analiz Sonucu:**")
                        st.dataframe(final_response.tabular_result, use_container_width=True)
                    _render_trace_xray(st, final_response.trace)
                elif accumulated_text:
                    answer_placeholder.markdown(accumulated_text)

    # ------------------------------------------------------------------
    # Tab 2: Knowledge Base & Ingestion
    # ------------------------------------------------------------------
    with tab_kb:
        st.header("Bilgi Tabanı & Veri Yükleme")

        up_col, web_col = st.columns(2)
        with up_col:
            st.subheader("Çoklu Dosya Yükleme")
            uploaded_files = st.file_uploader(
                "Dosyaları sürükleyip bırakın (.txt, .md, .pdf, .docx, .csv, .xlsx, .py, .json)",
                accept_multiple_files=True,
            )
            force_upload = st.checkbox("Değişmese bile zorla yeniden indeksle", value=False)
            if st.button("Yüklenen Dosyaları İndeksle", use_container_width=True) and uploaded_files:
                upload_dir = Path("V4/data/uploads") / selected_collection
                upload_dir.mkdir(parents=True, exist_ok=True)
                total_processed = 0
                total_skipped = 0
                for uf in uploaded_files:
                    safe_name = _sanitize_upload_filename(uf.name)
                    target_file = upload_dir / safe_name
                    target_file.write_bytes(uf.getvalue())
                    try:
                        res = pipeline.ingest_file(
                            file_path=target_file,
                            collection_id=selected_collection,
                            force=force_upload,
                        )
                        total_processed += res.processed_files
                        total_skipped += res.skipped_files
                    except FoundryRAGError as exc:
                        st.error(f"{uf.name}: {exc.message}")
                st.success(
                    f"Tamamlandı — İşlenen: {total_processed}, Atlanan (değişmemiş): {total_skipped}"
                )

        with web_col:
            st.subheader("Güvenli Web Kazıma (SSRF Korumalı)")
            url_input = st.text_input("Web Sayfası URL'si", placeholder="https://example.com/article")
            if st.button("URL'yi Kazı ve İndeksle", use_container_width=True):
                if not url_input.strip():
                    st.warning("Lütfen geçerli bir URL girin.")
                else:
                    try:
                        res = pipeline.ingest_url(
                            url=url_input.strip(),
                            collection_id=selected_collection,
                        )
                        st.success(
                            f"Web sayfası indekslendi (chunks={res.child_chunks_added}, {res.duration_ms:.1f} ms)."
                        )
                    except SecurityError as exc:
                        st.error(f"Güvenlik Engeli (SSRF/Kısıtlama): {exc.message}")
                    except FoundryRAGError as exc:
                        st.error(f"Kazıma Hatası: {exc.message}")

        st.divider()
        st.subheader("Tahribatsız V3 -> V4 Veritabanı Göçü")
        mig_col1, mig_col2 = st.columns([3, 1])
        legacy_source = mig_col1.text_input(
            "Kaynak V3 Veritabanı (Salt-Okunur)",
            value="knowledge_base.db",
        )
        if mig_col2.button("V3 -> V4 Göç Başlat", use_container_width=True):
            try:
                report = migrate_v3_to_v4(
                    source_db_path=legacy_source.strip(),
                    target_db_path=cfg.storage.db_path,
                    collection_id=selected_collection,
                )
                st.success(
                    f"Göç tamamlandı: {report.documents_migrated} belge, "
                    f"{report.parents_migrated} parent, {report.children_migrated} child "
                    f"({report.duration_ms:.1f} ms)."
                )
                if report.warnings:
                    st.warning("\n".join(report.warnings))
            except FoundryRAGError as exc:
                st.error(f"Göç Hatası: {exc.message}")

        st.divider()
        st.subheader("İndeksli Belgeler")
        docs = db.list_documents(collection_id=selected_collection)
        if docs:
            st.dataframe(
                [
                    {
                        "id": d.id,
                        "filename": d.filename,
                        "file_type": d.file_type.value,
                        "byte_size": d.byte_size,
                        "tags": ", ".join(d.tags),
                        "summary": d.summary[:120],
                    }
                    for d in docs
                ],
                use_container_width=True,
            )
        else:
            st.info("Bu koleksiyonda henüz indekslenmiş belge bulunmuyor.")

        st.subheader("Tablosal Veri Setleri")
        tables = db.list_tabular_datasets(collection_id=selected_collection)
        if tables:
            st.dataframe(
                [
                    {
                        "table_name": t.table_name,
                        "source_file": t.source_file,
                        "row_count": t.row_count,
                        "columns": ", ".join(t.columns),
                    }
                    for t in tables
                ],
                use_container_width=True,
            )
        else:
            st.info("Bu koleksiyonda henüz tablosal veri seti bulunmuyor.")

    # ------------------------------------------------------------------
    # Tab 3: Analytics & System Health
    # ------------------------------------------------------------------
    with tab_health:
        st.header("Analitik & Sistem Sağlığı")
        stats = db.get_stats(collection_id=selected_collection)
        integrity = db.check_integrity()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Belgeler", stats["documents"])
        m2.metric("Parent Chunks", stats["parent_chunks"])
        m3.metric("Child Chunks", stats["child_chunks"])
        m4.metric("Tablosal Setler", stats["tabular_datasets"])

        st.subheader("Dosya Türü Dağılımı")
        ft_counts = stats.get("file_type_counts", {})
        if ft_counts:
            st.bar_chart(ft_counts)
        else:
            st.info("Dosya türü verisi bulunmuyor.")

        st.subheader("Veritabanı & Donanım Durumu")
        h_col1, h_col2 = st.columns(2)
        h_col1.json(integrity)
        h_col2.json(hw.model_dump(mode="json"))

        st.subheader("Model Yaşam Döngüsü")
        st.json(
            {k.value: v.model_dump(mode="json") for k, v in mm.get_model_status().items()}
        )

    # ------------------------------------------------------------------
    # Tab 4: System Evaluation (Benchmark)
    # ------------------------------------------------------------------
    with tab_eval:
        st.header("Sistem Değerlendirme (Benchmark)")
        st.caption(
            "Deterministik kaynak/anahtar kelime metrikleri ve LLM-as-a-Judge (Faithfulness & Relevance) testi."
        )

        if st.button("Standart Benchmark'ı Çalıştır", type="primary"):
            with st.spinner("Değerlendirme vakaları çalıştırılıyor..."):
                summary = evaluator.run(collection_id=selected_collection)
                st.session_state["last_eval_summary"] = summary

        summary_obj: Optional[EvalRunSummary] = st.session_state.get("last_eval_summary")
        if summary_obj is not None:
            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Source Recall", f"{summary_obj.avg_source_recall:.2%}")
            k2.metric("Keyword Hit", f"{summary_obj.avg_keyword_hit_rate:.2%}")
            k3.metric("Faithfulness", f"{summary_obj.avg_faithfulness:.2f} / 5")
            k4.metric("Relevance", f"{summary_obj.avg_relevance:.2f} / 5")
            abs_acc = (
                f"{summary_obj.abstention_accuracy:.2%}"
                if summary_obj.abstention_accuracy is not None
                else "N/A"
            )
            k5.metric("Abstention Acc", abs_acc)
            k6.metric("Ort. Gecikme", f"{summary_obj.avg_latency_ms:.1f} ms")

            st.subheader("Vaka Bazlı Sonuçlar")
            st.dataframe(
                [
                    {
                        "case_id": r.case_id,
                        "category": r.category,
                        "source_recall": r.source_recall,
                        "keyword_hit_rate": r.keyword_hit_rate,
                        "faithfulness": r.faithfulness,
                        "relevance": r.relevance,
                        "abstained": r.abstained,
                        "abstention_correct": r.abstention_correct,
                        "latency_ms": r.latency_ms,
                    }
                    for r in summary_obj.results
                ],
                use_container_width=True,
            )

            st.download_button(
                label="Değerlendirme Raporunu JSON İndir",
                data=summary_obj.model_dump_json(indent=2),
                file_name=f"{summary_obj.run_id}.json",
                mime="application/json",
            )


def main() -> None:
    """Entry point when executed via ``streamlit run V4/ui/app_streamlit.py``."""
    render_app()


if __name__ == "__main__":
    main()


__all__ = [
    "format_citation_badge",
    "summarize_trace_rows",
    "render_app",
    "main",
]
