"""End-to-end offline tests for Phase 5: Evaluator, FastAPI REST/SSE, CLI, and Streamlit Studio."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from V4.agents.orchestrator import RAGOrchestrator
from V4.api.server import create_app
from V4.cli import main as cli_main
from V4.core.config import ApiConfig, AppConfig, LoggingConfig, ModelsConfig, StorageConfig
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    Citation,
    CRAGGrade,
    EvalRunSummary,
    IntentType,
    PipelineTrace,
    QueryResponse,
    StageMetric,
)
from V4.eval.evaluator import RAGEvaluator, build_default_eval_cases
from V4.ingestion.pipeline import IngestionPipeline
from V4.storage.database import DatabaseManager

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "documents"
LEGACY_V3_DB = REPO_ROOT / "knowledge_base.db"
TEST_API_KEY = "test-v4-secret-key"


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw Server-Sent Events stream into ``(event_name, json_data)`` tuples."""
    frames: list[tuple[str, dict[str, Any]]] = []
    blocks = [blk.strip() for blk in raw_text.split("\n\n") if blk.strip()]
    for block in blocks:
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if event_name and data_lines:
            payload = json.loads("\n".join(data_lines))
            frames.append((event_name, payload))
    return frames


def _make_api_config(db_path: Path) -> AppConfig:
    """Build an isolated mock AppConfig with a dedicated API key."""
    return AppConfig(
        models=ModelsConfig(
            mock_mode=True,
            low_memory_mode=True,
            embedding_dim=128,
            idle_unload_seconds=60,
        ),
        storage=StorageConfig(db_path=str(db_path)),
        api=ApiConfig(
            host="127.0.0.1",
            port=8000,
            api_key=TEST_API_KEY,
        ),
        logging=LoggingConfig(level="WARNING"),
    )


# ---------------------------------------------------------------------------
# 1. RAGEvaluator Tests
# ---------------------------------------------------------------------------


def test_rag_evaluator_end_to_end(tmp_path: Path) -> None:
    """Index real documents/ into a temp DB and verify RAGEvaluator metrics & JSON export."""
    cfg = _make_api_config(tmp_path / "eval_kb.db")
    with DatabaseManager(cfg.storage) as db, FoundryModelManager(config=cfg.models, mock=True) as mm:
        pipeline = IngestionPipeline(db=db, model_manager=mm, config=cfg.ingestion)
        ingest_res = pipeline.ingest_directory(DOCS_DIR, collection_id="default")
        assert ingest_res.processed_files == 3
        assert ingest_res.tabular_tables_added >= 1

        orchestrator = RAGOrchestrator(config=cfg, db=db, model_manager=mm)
        evaluator = RAGEvaluator(orchestrator=orchestrator, model_manager=mm)

        cases = build_default_eval_cases(collection_id="default")
        assert len(cases) >= 5

        summary = evaluator.run(cases=cases, collection_id="default")
        assert isinstance(summary, EvalRunSummary)
        assert summary.mock_mode is True
        assert summary.total_cases >= 5
        assert summary.abstention_accuracy == 1.0
        assert summary.avg_source_recall > 0.5
        assert summary.avg_faithfulness >= 3.0
        assert summary.avg_relevance >= 3.0
        assert summary.avg_latency_ms >= 0.0

        report_path = tmp_path / "reports" / "eval_summary.json"
        written = evaluator.export_report(summary, report_path)
        assert written == report_path
        assert report_path.is_file()
        loaded = EvalRunSummary.model_validate_json(report_path.read_text(encoding="utf-8"))
        assert loaded.run_id == summary.run_id
        assert loaded.total_cases == summary.total_cases


# ---------------------------------------------------------------------------
# 2. FastAPI TestClient REST, Security & SSE Tests
# ---------------------------------------------------------------------------


def test_fastapi_rest_security_and_sse(tmp_path: Path) -> None:
    """Verify public /health, X-API-Key auth, CRUD, SSRF 403, query, SSE stream, sessions, eval."""
    cfg = _make_api_config(tmp_path / "api_kb.db")
    db = DatabaseManager(cfg.storage)
    mm = FoundryModelManager(config=cfg.models, mock=True)
    app = create_app(config=cfg, db=db, model_manager=mm)
    client = TestClient(app)
    headers = {"X-API-Key": TEST_API_KEY}

    try:
        # Public /health
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health_body = health_res.json()
        assert health_body["status"] == "ok"
        assert health_body["database"]["ok"] is True
        assert health_body["database"]["fts5_enabled"] is True
        assert "hardware" in health_body
        assert "stats" in health_body

        # Missing or invalid X-API-Key -> 401
        bad_headers = {"X-API-Key": "wrong-key"}
        for method, path, body in (
            ("GET", "/models", None),
            ("GET", "/collections", None),
            ("POST", "/ingest", {"dir_path": str(DOCS_DIR)}),
            ("POST", "/query", {"query": "Merhaba"}),
            ("POST", "/query/stream", {"query": "Merhaba"}),
        ):
            r_missing = client.request(method, path, json=body)
            assert r_missing.status_code == 401, f"{method} {path} should require API key"
            r_wrong = client.request(method, path, json=body, headers=bad_headers)
            assert r_wrong.status_code == 401, f"{method} {path} should reject invalid API key"

        # Models status & unload
        m_res = client.get("/models", headers=headers)
        assert m_res.status_code == 200
        assert "llm" in m_res.json() and "embedding" in m_res.json()

        u_res = client.post("/models/unload", headers=headers)
        assert u_res.status_code == 200
        assert u_res.json()["unloaded"] is True

        # Collections CRUD
        c_create = client.post(
            "/collections",
            json={"name": "Sprint Docs", "description": "Test collection", "collection_id": "sprint"},
            headers=headers,
        )
        assert c_create.status_code == 201
        assert c_create.json()["id"] == "sprint"

        c_list = client.get("/collections", headers=headers)
        assert c_list.status_code == 200
        assert any(col["id"] == "sprint" for col in c_list.json())

        c_del_ok = client.delete("/collections/sprint", headers=headers)
        assert c_del_ok.status_code == 200
        assert c_del_ok.json()["deleted"] is True

        c_del_default = client.delete("/collections/default", headers=headers)
        assert c_del_default.status_code == 400

        # Ingest real documents/ directory
        ing_res = client.post(
            "/ingest",
            json={"collection_id": "default", "dir_path": str(DOCS_DIR)},
            headers=headers,
        )
        assert ing_res.status_code == 200
        ing_body = ing_res.json()
        assert ing_body["processed_files"] == 3
        assert ing_body["tabular_tables_added"] >= 1

        # SSRF protection -> 403 Forbidden
        ssrf_res = client.post(
            "/ingest",
            json={"collection_id": "default", "url": "http://127.0.0.1/admin"},
            headers=headers,
        )
        assert ssrf_res.status_code == 403
        assert ssrf_res.json()["error_type"] == "SecurityError"

        # Query 1: RAG QA with verified citations
        q_rag = client.post(
            "/query",
            json={
                "query": "Final staj raporunun son teslim tarihi nedir?",
                "collection_id": "default",
                "use_cache": False,
            },
            headers=headers,
        )
        assert q_rag.status_code == 200
        rag_resp = QueryResponse.model_validate(q_rag.json())
        assert rag_resp.abstained is False
        assert "24 Temmuz" in rag_resp.answer
        assert len(rag_resp.citations) >= 1

        # Query 2: TABULAR_ANALYSIS with sql_executed and tabular_result
        q_tab = client.post(
            "/query",
            json={
                "query": "staj_takvimi.csv tablosundaki toplam satır sayısını ve kayıtları göster",
                "collection_id": "default",
                "use_cache": False,
            },
            headers=headers,
        )
        assert q_tab.status_code == 200
        tab_resp = QueryResponse.model_validate(q_tab.json())
        assert tab_resp.intent == IntentType.TABULAR_ANALYSIS
        assert tab_resp.sql_executed is not None
        assert tab_resp.tabular_result is not None and len(tab_resp.tabular_result) >= 1

        # Query 3: Out-of-domain abstention
        q_ood = client.post(
            "/query",
            json={
                "query": "Mars kolonisinde stajyerlere uzay mekiği servisi sağlanıyor mu?",
                "collection_id": "default",
                "use_cache": False,
            },
            headers=headers,
        )
        assert q_ood.status_code == 200
        ood_resp = QueryResponse.model_validate(q_ood.json())
        assert ood_resp.abstained is True

        # Streaming SSE (/query/stream)
        with client.stream(
            "POST",
            "/query/stream",
            json={
                "query": "Microsoft Foundry Local hangi donanımları destekler?",
                "collection_id": "default",
                "use_cache": False,
            },
            headers=headers,
        ) as stream_res:
            assert stream_res.status_code == 200
            assert "text/event-stream" in stream_res.headers.get("content-type", "")
            raw_sse = "".join(stream_res.iter_text())

        frames = _parse_sse_frames(raw_sse)
        event_types = [ev for ev, _ in frames]
        assert "stage_start" in event_types
        assert "token" in event_types
        assert "trace" in event_types
        assert "done" in event_types

        # Sessions & Messages
        s_create = client.post(
            "/sessions",
            json={"title": "API Test Oturumu", "collection_id": "default"},
            headers=headers,
        )
        assert s_create.status_code == 201
        session_id = s_create.json()["id"]

        s_list = client.get("/sessions", headers=headers)
        assert s_list.status_code == 200
        assert any(s["id"] == session_id for s in s_list.json())

        # Persist a turn via /query with session_id
        q_sess = client.post(
            "/query",
            json={
                "query": "Mentor Barbaros Bey toplantısı ne zaman?",
                "collection_id": "default",
                "session_id": session_id,
                "use_cache": False,
            },
            headers=headers,
        )
        assert q_sess.status_code == 200

        s_msgs = client.get(f"/sessions/{session_id}/messages", headers=headers)
        assert s_msgs.status_code == 200
        assert len(s_msgs.json()) == 2

        s_del = client.delete(f"/sessions/{session_id}", headers=headers)
        assert s_del.status_code == 200
        assert s_del.json()["deleted"] is True

        # Evaluation endpoint
        e_res = client.post(
            "/eval/run",
            json={"collection_id": "default"},
            headers=headers,
        )
        assert e_res.status_code == 200
        e_summary = EvalRunSummary.model_validate(e_res.json())
        assert e_summary.total_cases >= 5
        assert e_summary.abstention_accuracy == 1.0
    finally:
        mm.unload_all()
        db.close()


# ---------------------------------------------------------------------------
# 3. Unified CLI Tests
# ---------------------------------------------------------------------------


def test_cli_commands_and_subprocess_smoke(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify health, migrate, ingest, query (sync+stream), eval, and --help smoke test."""
    # 1) health --mock --json
    health_db = tmp_path / "cli_health.db"
    rc = cli_main(["health", "--db", str(health_db), "--mock", "--json"])
    assert rc == 0
    health_out = json.loads(capsys.readouterr().out)
    assert health_out["status"] == "ok"
    assert health_out["mock_mode"] is True

    # 2) migrate --source knowledge_base.db --target <tmp_db> --json (non-destructive!)
    assert LEGACY_V3_DB.is_file(), "Legacy knowledge_base.db must exist for migration test"
    before_sha = _sha256_file(LEGACY_V3_DB)
    mig_db = tmp_path / "migrated_v4.db"
    rc = cli_main(
        [
            "migrate",
            "--source",
            str(LEGACY_V3_DB),
            "--target",
            str(mig_db),
            "--json",
        ]
    )
    assert rc == 0
    mig_out = json.loads(capsys.readouterr().out)
    assert mig_out["documents_migrated"] == 3
    assert _sha256_file(LEGACY_V3_DB) == before_sha

    # 3) ingest --dir documents --db <tmp_db> --mock --json
    cli_db = tmp_path / "cli_kb.db"
    rc = cli_main(
        [
            "ingest",
            "--dir",
            str(DOCS_DIR),
            "--db",
            str(cli_db),
            "--mock",
            "--json",
        ]
    )
    assert rc == 0
    ingest_out = json.loads(capsys.readouterr().out)
    assert ingest_out["processed_files"] == 3

    # 4) query (sync + --json)
    rc = cli_main(
        [
            "query",
            "Final staj raporunun son teslim tarihi nedir?",
            "--db",
            str(cli_db),
            "--mock",
            "--json",
        ]
    )
    assert rc == 0
    query_resp = QueryResponse.model_validate_json(capsys.readouterr().out)
    assert query_resp.abstained is False
    assert "24 Temmuz" in query_resp.answer
    assert len(query_resp.citations) >= 1

    # 5) query (--stream)
    rc = cli_main(
        [
            "query",
            "Microsoft Foundry Local nedir?",
            "--db",
            str(cli_db),
            "--mock",
            "--stream",
        ]
    )
    assert rc == 0
    stream_out = capsys.readouterr().out
    assert len(stream_out.strip()) > 0
    assert "Foundry Local" in stream_out

    # 6) eval --output <tmp_eval.json> --json
    eval_file = tmp_path / "cli_eval_report.json"
    rc = cli_main(
        [
            "eval",
            "--db",
            str(cli_db),
            "--mock",
            "--output",
            str(eval_file),
            "--json",
        ]
    )
    assert rc == 0
    eval_out = json.loads(capsys.readouterr().out)
    assert eval_out["total_cases"] >= 5
    assert eval_file.is_file()
    saved_summary = EvalRunSummary.model_validate_json(eval_file.read_text(encoding="utf-8"))
    assert saved_summary.total_cases == eval_out["total_cases"]

    # 7) Subprocess smoke test: python -m V4.cli --help
    proc = subprocess.run(
        [sys.executable, "-m", "V4.cli", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "Foundry Local RAG V4.0" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Streamlit Studio Import & Pure Helper Sanity Tests
# ---------------------------------------------------------------------------


def test_streamlit_module_import_and_helpers() -> None:
    """Ensure V4.ui.app_streamlit imports cleanly without Streamlit runtime side effects."""
    import V4.ui.app_streamlit as studio

    verified_cit = Citation(
        index=1,
        chunk_id="chk_1",
        document_id="doc_1",
        source_file="staj_rehberi.txt",
        section_path="Teslim Detayları",
        page_number=2,
        line_start=7,
        line_end=10,
        snippet="Final staj raporunun son teslim tarihi 24 Temmuz 2026 saat 17:00'dir.",
        score=0.912,
        verified=True,
    )
    badge_ok = studio.format_citation_badge(verified_cit)
    assert "[1]" in badge_ok
    assert "staj_rehberi.txt" in badge_ok
    assert "Teslim Detayları" in badge_ok
    assert "s.2" in badge_ok
    assert "satır 7-10" in badge_ok
    assert "Doğrulandı" in badge_ok

    unverified_cit = verified_cit.model_copy(update={"index": 2, "verified": False})
    badge_warn = studio.format_citation_badge(unverified_cit)
    assert "[2]" in badge_warn
    assert "UYARI" in badge_warn

    trace = PipelineTrace(
        trace_id="tr_test123",
        query="Test sorusu",
        intent=IntentType.RAG_QA,
        crag_grade=CRAGGrade.HIGH,
    )
    trace.add_stage(
        StageMetric(
            stage="retrieval",
            duration_ms=12.5,
            status="ok",
            metadata={"hits": 4},
        )
    )
    trace.add_stage(
        StageMetric(
            stage="generation",
            duration_ms=25.0,
            status="ok",
        )
    )
    rows = studio.summarize_trace_rows(trace)
    assert len(rows) == 2
    assert rows[0]["stage"] == "retrieval"
    assert rows[0]["duration_ms"] == 12.5
    assert rows[1]["stage"] == "generation"
    assert rows[1]["status"] == "ok"
