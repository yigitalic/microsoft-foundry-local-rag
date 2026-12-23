"""Unified Command-Line Interface for Microsoft Foundry Local RAG V4.0.

Usage:
    python -m V4.cli <command> [options]

Commands:
    health   Check database integrity, stats, hardware, and model status.
    migrate  Non-destructively migrate a legacy V3 SQLite database to V4.
    ingest   Ingest a local file, directory, or web URL into a collection.
    query    Ask a question using the Agentic CRAG orchestrator (sync or stream).
    eval     Run the automated RAG evaluation benchmark and export reports.
    serve    Launch the FastAPI REST & SSE server via Uvicorn.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Union

from V4.agents.orchestrator import RAGOrchestrator
from V4.api.server import create_app
from V4.core.config import AppConfig, load_config
from V4.core.exceptions import FoundryRAGError
from V4.core.logging_utils import get_hardware_status, get_logger, setup_logging
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import QueryRequest, QueryResponse, StreamEventType
from V4.eval.evaluator import RAGEvaluator
from V4.ingestion.pipeline import IngestionPipeline
from V4.storage.database import DatabaseManager
from V4.storage.migrator import migrate_v3_to_v4

logger = get_logger(__name__)


def _write_out(text: str = "") -> None:
    """Write a line to stdout without using built-in print()."""
    sys.stdout.write(f"{text}\n")
    sys.stdout.flush()


def _write_err(text: str) -> None:
    """Write an error line to stderr without using built-in print()."""
    sys.stderr.write(f"{text}\n")
    sys.stderr.flush()


def _write_json(payload: Any) -> None:
    """Serialize any JSON-compatible object to formatted UTF-8 stdout."""
    _write_out(json.dumps(payload, indent=2, ensure_ascii=False, default=str))


def _build_subcommand_common_parser() -> argparse.ArgumentParser:
    """Build shared optional flags usable after any subcommand name."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        dest="config_path",
        default=argparse.SUPPRESS,
        help="Path to YAML configuration file (e.g. V4/config.yaml).",
    )
    common.add_argument(
        "--db",
        dest="db_path",
        default=argparse.SUPPRESS,
        help="Override SQLite database path.",
    )
    common.add_argument(
        "--mock",
        dest="mock_mode",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Force deterministic offline mock mode (no Foundry Local SDK needed).",
    )
    common.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output.",
    )
    return common


def build_parser() -> argparse.ArgumentParser:
    """Construct and return the top-level CLI ArgumentParser."""
    parser = argparse.ArgumentParser(
        prog="python -m V4.cli",
        description="Microsoft Foundry Local RAG V4.0 — Unified CLI",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to YAML configuration file (e.g. V4/config.yaml).",
    )
    parser.add_argument(
        "--db",
        dest="db_path",
        default=None,
        help="Override SQLite database path.",
    )
    parser.add_argument(
        "--mock",
        dest="mock_mode",
        action="store_true",
        default=False,
        help="Force deterministic offline mock mode.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )

    sub_common = _build_subcommand_common_parser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1) health
    subparsers.add_parser(
        "health",
        parents=[sub_common],
        help="Inspect database integrity, stats, hardware, and model status.",
    )

    # 2) migrate
    migrate_p = subparsers.add_parser(
        "migrate",
        parents=[sub_common],
        help="Non-destructively migrate a legacy V3 SQLite database into V4.",
    )
    migrate_p.add_argument(
        "--source",
        required=True,
        help="Path to legacy V3 knowledge_base.db (opened strictly read-only).",
    )
    migrate_p.add_argument(
        "--target",
        default=None,
        help="Target V4 SQLite database path (defaults to --db or config storage.db_path).",
    )
    migrate_p.add_argument(
        "--collection",
        default="default",
        help="Target V4 collection ID (default: 'default').",
    )

    # 3) ingest
    ingest_p = subparsers.add_parser(
        "ingest",
        parents=[sub_common],
        help="Ingest a local file, directory, or web URL into a collection.",
    )
    source_group = ingest_p.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--file", dest="file_path", help="Single file path to ingest.")
    source_group.add_argument("--dir", dest="dir_path", help="Directory path to ingest.")
    source_group.add_argument("--url", dest="url", help="Web URL to scrape and ingest.")
    ingest_p.add_argument(
        "--collection",
        default="default",
        help="Target collection ID (default: 'default').",
    )
    ingest_p.add_argument(
        "--no-recursive",
        action="store_true",
        default=False,
        help="Disable recursive directory traversal.",
    )
    ingest_p.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force re-indexing even if SHA-256 hash is unchanged.",
    )

    # 4) query
    query_p = subparsers.add_parser(
        "query",
        parents=[sub_common],
        help="Run a synchronous or streaming Agentic CRAG query.",
    )
    query_p.add_argument("question", help="User question to answer.")
    query_p.add_argument(
        "--collection",
        default="default",
        help="Target collection ID (default: 'default').",
    )
    query_p.add_argument(
        "--session",
        dest="session_id",
        default=None,
        help="Optional persistent chat session ID.",
    )
    query_p.add_argument(
        "--top-k",
        dest="top_k",
        type=int,
        default=None,
        help="Override final top-k retrieved chunks.",
    )
    query_p.add_argument(
        "--no-cache",
        action="store_true",
        default=False,
        help="Bypass the query cache.",
    )
    query_p.add_argument(
        "--no-rerank",
        action="store_true",
        default=False,
        help="Disable batch LLM reranking.",
    )
    query_p.add_argument(
        "--no-multi-query",
        action="store_true",
        default=False,
        help="Disable multi-query expansion.",
    )
    query_p.add_argument(
        "--hyde",
        action="store_true",
        default=False,
        help="Enable HyDE hypothetical document retrieval.",
    )
    query_p.add_argument(
        "--no-crag",
        action="store_true",
        default=False,
        help="Disable CRAG relevance grading and retry.",
    )
    query_p.add_argument(
        "--stream",
        action="store_true",
        default=False,
        help="Stream tokens and pipeline stages live to stdout.",
    )

    # 5) eval
    eval_p = subparsers.add_parser(
        "eval",
        parents=[sub_common],
        help="Run automated RAG benchmark evaluation.",
    )
    eval_p.add_argument(
        "--collection",
        default="default",
        help="Collection ID to evaluate (default: 'default').",
    )
    eval_p.add_argument(
        "--output",
        dest="output_path",
        default=None,
        help="Optional path to export JSON evaluation report.",
    )

    # 6) serve
    serve_p = subparsers.add_parser(
        "serve",
        parents=[sub_common],
        help="Launch the FastAPI REST & SSE server.",
    )
    serve_p.add_argument(
        "--host",
        default=None,
        help="Bind host (defaults to config api.host).",
    )
    serve_p.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (defaults to config api.port).",
    )
    serve_p.add_argument(
        "--api-key",
        dest="api_key",
        default=None,
        help="Override X-API-Key secret.",
    )

    return parser


def _resolve_config(args: argparse.Namespace) -> AppConfig:
    """Load hierarchical AppConfig applying CLI flag overrides."""
    overrides: dict[str, Any] = {}
    if getattr(args, "mock_mode", False):
        overrides.setdefault("models", {})["mock_mode"] = True
    if getattr(args, "db_path", None):
        overrides.setdefault("storage", {})["db_path"] = str(args.db_path)
    if getattr(args, "host", None):
        overrides.setdefault("api", {})["host"] = str(args.host)
    if getattr(args, "port", None) is not None:
        overrides.setdefault("api", {})["port"] = int(args.port)
    if getattr(args, "api_key", None):
        overrides.setdefault("api", {})["api_key"] = str(args.api_key)

    yaml_path: Optional[Union[str, Path]] = getattr(args, "config_path", None)
    cfg = load_config(yaml_path=yaml_path, overrides=overrides or None)
    # Keep CLI output clean when --json is active by raising log threshold if needed.
    if getattr(args, "json_output", False) and cfg.logging.level in {"DEBUG", "INFO"}:
        cfg = cfg.model_copy(
            update={"logging": cfg.logging.model_copy(update={"level": "WARNING"})}
        )
    setup_logging(cfg.logging)
    return cfg


def _cmd_health(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``health`` subcommand."""
    with DatabaseManager(cfg.storage) as db, FoundryModelManager(config=cfg.models) as mm:
        integrity = db.check_integrity()
        stats = db.get_stats()
        hardware = get_hardware_status(
            low_memory_mode=cfg.models.low_memory_mode
        ).model_dump(mode="json")
        models = {
            kind.value: info.model_dump(mode="json")
            for kind, info in mm.get_model_status().items()
        }
        payload = {
            "status": "ok" if integrity.get("ok") else "degraded",
            "version": cfg.version,
            "db_path": cfg.storage.db_path,
            "mock_mode": mm.mock,
            "database": integrity,
            "hardware": hardware,
            "stats": stats,
            "models": models,
        }

    if args.json_output:
        _write_json(payload)
    else:
        _write_out(f"Foundry Local RAG V{cfg.version} — Health Check")
        _write_out(f"  Mode       : {'MOCK (offline)' if payload['mock_mode'] else 'LIVE'}")
        _write_out(f"  Database   : {cfg.storage.db_path} (ok={integrity['ok']}, wal={integrity['wal_mode']}, fts5={integrity['fts5_enabled']})")
        _write_out(
            f"  Stats      : collections={stats['collections']}, docs={stats['documents']}, "
            f"parents={stats['parent_chunks']}, children={stats['child_chunks']}, tables={stats['tabular_datasets']}"
        )
        _write_out(
            f"  Hardware   : CPU={hardware['cpu_percent']}%, RAM={hardware['ram_available_gb']}/{hardware['ram_total_gb']} GB avail "
            f"(low_memory_mode={hardware['low_memory_mode']})"
        )
        for name, minfo in models.items():
            _write_out(
                f"  Model[{name}] : alias={minfo['alias']} loaded={minfo['loaded']}"
            )
    return 0


def _cmd_migrate(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``migrate`` subcommand."""
    target_db = args.target or cfg.storage.db_path
    report = migrate_v3_to_v4(
        source_db_path=args.source,
        target_db_path=target_db,
        collection_id=args.collection,
    )
    if args.json_output:
        _write_json(report.model_dump(mode="json"))
    else:
        _write_out("V3 -> V4 Non-Destructive Migration Completed")
        _write_out(f"  Source     : {report.source_db}")
        _write_out(f"  Target     : {report.target_db} (collection='{report.collection_id}')")
        _write_out(
            f"  Migrated   : docs={report.documents_migrated}, parents={report.parents_migrated}, "
            f"children={report.children_migrated}, sessions={report.sessions_migrated}, "
            f"messages={report.messages_migrated}"
        )
        _write_out(f"  Duration   : {report.duration_ms:.1f} ms")
        if report.warnings:
            _write_out(f"  Warnings   : {len(report.warnings)}")
            for warn in report.warnings:
                _write_out(f"    - {warn}")
    return 0


def _cmd_ingest(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``ingest`` subcommand."""
    with DatabaseManager(cfg.storage) as db, FoundryModelManager(config=cfg.models) as mm:
        pipeline = IngestionPipeline(
            db=db,
            model_manager=mm,
            config=cfg.ingestion,
        )
        if args.file_path:
            result = pipeline.ingest_file(
                file_path=args.file_path,
                collection_id=args.collection,
                force=args.force,
            )
        elif args.dir_path:
            result = pipeline.ingest_directory(
                dir_path=args.dir_path,
                collection_id=args.collection,
                recursive=not args.no_recursive,
                force=args.force,
            )
        else:
            result = pipeline.ingest_url(
                url=args.url,
                collection_id=args.collection,
                force=args.force,
            )

    if args.json_output:
        _write_json(result.model_dump(mode="json"))
    else:
        _write_out(f"Ingestion Completed (collection='{result.collection_id}')")
        _write_out(
            f"  Files      : processed={result.processed_files}, skipped={result.skipped_files}, failed={result.failed_files}"
        )
        _write_out(
            f"  Indexed    : docs={result.documents_added}, parents={result.parent_chunks_added}, "
            f"children={result.child_chunks_added}, tables={result.tabular_tables_added}"
        )
        _write_out(f"  Duration   : {result.duration_ms:.1f} ms")
        if result.errors:
            _write_out("  Errors:")
            for err in result.errors:
                _write_out(f"    - {err}")
    return 0


def _render_query_response_text(response: QueryResponse) -> None:
    """Render a human-readable summary of a ``QueryResponse`` to stdout."""
    _write_out(response.answer)
    if response.citations:
        _write_out("")
        _write_out("Kaynaklar:")
        for cit in response.citations:
            loc_parts: list[str] = []
            if cit.section_path:
                loc_parts.append(cit.section_path)
            if cit.page_number is not None:
                loc_parts.append(f"s.{cit.page_number}")
            if cit.line_start is not None:
                loc_parts.append(f"satir {cit.line_start}-{cit.line_end or cit.line_start}")
            loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
            badge = "" if cit.verified else " [DOGRULANMADI]"
            _write_out(f"  [{cit.index}] {cit.source_file}{loc} | skor={cit.score:.3f}{badge}")
    if response.sql_executed:
        _write_out("")
        _write_out(f"SQL: {response.sql_executed}")
    trace = response.trace
    _write_out("")
    _write_out(
        f"[Trace {trace.trace_id}] intent={response.intent.value} | "
        f"crag={trace.crag_grade.value if trace.crag_grade else 'N/A'} | "
        f"cache_hit={trace.cache_hit} | abstained={response.abstained} | "
        f"duration={trace.total_duration_ms:.1f} ms"
    )


def _cmd_query(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``query`` subcommand (synchronous or streaming)."""
    request = QueryRequest(
        query=args.question,
        collection_id=args.collection,
        session_id=args.session_id,
        top_k=args.top_k,
        use_cache=not args.no_cache,
        use_reranker=False if args.no_rerank else None,
        use_multi_query=False if args.no_multi_query else None,
        use_hyde=True if args.hyde else None,
        use_crag=False if args.no_crag else None,
        stream=bool(args.stream),
    )

    with DatabaseManager(cfg.storage) as db, FoundryModelManager(config=cfg.models) as mm:
        orchestrator = RAGOrchestrator(config=cfg, db=db, model_manager=mm)

        if args.stream:
            final_response: Optional[QueryResponse] = None
            streamed_any_token = False
            for event in orchestrator.query_stream(request):
                if event.event_type == StreamEventType.TOKEN and not args.json_output:
                    sys.stdout.write(str(event.data or ""))
                    sys.stdout.flush()
                    streamed_any_token = True
                elif event.event_type == StreamEventType.DONE:
                    if isinstance(event.data, QueryResponse):
                        final_response = event.data
                    elif isinstance(event.data, dict):
                        final_response = QueryResponse.model_validate(event.data)
                elif event.event_type == StreamEventType.ERROR:
                    _write_err(f"Stream error: {event.data}")
                    return 1

            if args.json_output:
                if final_response is not None:
                    _write_json(final_response.model_dump(mode="json"))
                else:
                    _write_json({"error": "No final response produced."})
                    return 1
            else:
                if streamed_any_token:
                    _write_out("")
                if final_response is not None:
                    if final_response.citations:
                        _write_out("Kaynaklar:")
                        for cit in final_response.citations:
                            _write_out(f"  [{cit.index}] {cit.source_file} (skor={cit.score:.3f})")
                    trace = final_response.trace
                    _write_out(
                        f"[Trace {trace.trace_id}] intent={final_response.intent.value} | "
                        f"duration={trace.total_duration_ms:.1f} ms"
                    )
            return 0

        response = orchestrator.query(request)

    if args.json_output:
        _write_json(response.model_dump(mode="json"))
    else:
        _render_query_response_text(response)
    return 0


def _cmd_eval(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``eval`` subcommand."""
    with DatabaseManager(cfg.storage) as db, FoundryModelManager(config=cfg.models) as mm:
        orchestrator = RAGOrchestrator(config=cfg, db=db, model_manager=mm)
        evaluator = RAGEvaluator(orchestrator=orchestrator, model_manager=mm)
        summary = evaluator.run(collection_id=args.collection)
        exported_path: Optional[Path] = None
        if args.output_path:
            exported_path = evaluator.export_report(summary, args.output_path)

    if args.json_output:
        payload = summary.model_dump(mode="json")
        if exported_path is not None:
            payload["exported_path"] = str(exported_path)
        _write_json(payload)
    else:
        _write_out(f"Evaluation Run {summary.run_id} (mock_mode={summary.mock_mode})")
        _write_out(f"  Cases               : {summary.total_cases}")
        _write_out(f"  Avg Source Recall   : {summary.avg_source_recall:.3f}")
        _write_out(f"  Avg Keyword Hit     : {summary.avg_keyword_hit_rate:.3f}")
        _write_out(f"  Avg Faithfulness    : {summary.avg_faithfulness:.2f} / 5.0")
        _write_out(f"  Avg Relevance       : {summary.avg_relevance:.2f} / 5.0")
        _write_out(f"  Abstention Accuracy : {summary.abstention_accuracy}")
        _write_out(f"  Avg Latency         : {summary.avg_latency_ms:.1f} ms")
        if exported_path is not None:
            _write_out(f"  Report Saved        : {exported_path}")
    return 0


def _cmd_serve(args: argparse.Namespace, cfg: AppConfig) -> int:
    """Execute the ``serve`` subcommand using Uvicorn."""
    import uvicorn

    app = create_app(config=cfg)
    _write_out(
        f"Starting Foundry Local RAG V{cfg.version} API on "
        f"http://{cfg.api.host}:{cfg.api.port} (mock_mode={cfg.models.mock_mode})"
    )
    uvicorn.run(app, host=cfg.api.host, port=cfg.api.port)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Main CLI entry point returning a standard process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    try:
        cfg = _resolve_config(args)
        if args.command == "health":
            return _cmd_health(args, cfg)
        if args.command == "migrate":
            return _cmd_migrate(args, cfg)
        if args.command == "ingest":
            return _cmd_ingest(args, cfg)
        if args.command == "query":
            return _cmd_query(args, cfg)
        if args.command == "eval":
            return _cmd_eval(args, cfg)
        if args.command == "serve":
            return _cmd_serve(args, cfg)
        _write_err(f"Unknown command: {args.command}")
        return 2
    except FoundryRAGError as exc:
        logger.error("CLI domain error: %s", exc)
        if getattr(args, "json_output", False):
            _write_json(exc.to_dict())
        else:
            _write_err(f"Error [{type(exc).__name__}]: {exc.message}")
        return 1
    except Exception as exc:
        logger.error("CLI unexpected error: %s", exc)
        if getattr(args, "json_output", False):
            _write_json({"error_type": type(exc).__name__, "message": str(exc)})
        else:
            _write_err(f"Unexpected Error [{type(exc).__name__}]: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
