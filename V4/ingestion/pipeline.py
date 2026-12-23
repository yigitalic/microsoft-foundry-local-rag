"""Incremental SHA-256 ingestion pipeline with Parent-Child indexing for V4.0."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Optional, Union
from urllib.parse import urlsplit

import numpy as np

from V4.core.config import IngestionConfig
from V4.core.exceptions import (
    FoundryRAGError,
    IngestionError,
    SecurityError,
    StorageError,
)
from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    ChunkRecord,
    DocumentRecord,
    FileType,
    IngestionResult,
    TabularDatasetRecord,
)
from V4.ingestion.chunker import HierarchicalChunker
from V4.ingestion.parsers import (
    SUPPORTED_EXTENSIONS,
    ParsedDocument,
    ParsedTable,
    parse_file,
    sanitize_table_name,
)
from V4.ingestion.web_scraper import SafeWebScraper
from V4.storage.database import DatabaseManager

logger = get_logger(__name__)

_SUMMARY_LINE_RE = re.compile(r"^\s*(?:Summary|Özet)\s*:\s*(.+)$", flags=re.IGNORECASE)
_TAGS_LINE_RE = re.compile(r"^\s*(?:Tags|Etiketler)\s*:\s*(.+)$", flags=re.IGNORECASE)


def _build_document_id(collection_id: str, normalized_source: str) -> str:
    """Generate a deterministic document ID scoped to collection and source path."""
    digest = hashlib.sha256(
        f"{collection_id}:{normalized_source}".encode("utf-8")
    ).hexdigest()[:16]
    return f"doc_{digest}"


def _build_unique_table_name(
    table: ParsedTable,
    filename: str,
    doc_id: str,
    table_index: int,
    total_tables: int,
) -> str:
    """Build a collision-free, SQLite-safe table name prefixed with ``tab_``."""
    stem = Path(filename).stem
    doc_hash8 = hashlib.sha256(doc_id.encode("utf-8")).hexdigest()[:8]
    sheet_part = table.sheet_name if total_tables > 1 else None
    suffix = f"{doc_hash8}_{table_index}" if total_tables > 1 else doc_hash8
    return sanitize_table_name(stem=stem, sheet_name=sheet_part, suffix=suffix)


def _parse_summary_and_tags(raw_output: str) -> tuple[str, list[str]]:
    """Extract ``Summary:`` and up to 5 comma-separated ``Tags:`` from LLM output."""
    summary = ""
    tags: list[str] = []

    for line in raw_output.splitlines():
        sum_match = _SUMMARY_LINE_RE.match(line)
        if sum_match and not summary:
            summary = sum_match.group(1).strip()
            continue
        tags_match = _TAGS_LINE_RE.match(line)
        if tags_match and not tags:
            raw_tags = tags_match.group(1)
            for item in raw_tags.split(","):
                cleaned = item.strip().strip("#").strip()
                if cleaned and cleaned not in tags:
                    tags.append(cleaned)
                if len(tags) >= 5:
                    break

    if not summary and raw_output.strip():
        summary = re.sub(r"\s+", " ", raw_output).strip()[:240]

    return summary, tags[:5]


def _url_to_filename(final_url: str) -> str:
    """Derive a human-readable source filename label from a scraped URL."""
    parsed = urlsplit(final_url)
    host = parsed.netloc or "web"
    path_part = parsed.path.strip("/")
    if not path_part:
        return host
    compact_path = path_part.replace("/", "_")[:60]
    return f"{host}/{compact_path}"


class IngestionPipeline:
    """End-to-end document, directory, and web ingestion pipeline for V4.0.

    Features:
    - SHA-256 incremental change detection (skips unchanged documents).
    - Clean re-indexing via ``db.delete_document(...)`` before re-insertion.
    - FK-safe Parent-before-Child persistence with batched child embeddings.
    - Automatic tabular dataset registration for CSV/XLSX files.
    - Optional LLM document summary/tagging and contextual chunk enrichment.
    """

    def __init__(
        self,
        db: DatabaseManager,
        model_manager: FoundryModelManager,
        config: Optional[IngestionConfig] = None,
        scraper: Optional[SafeWebScraper] = None,
    ) -> None:
        self.db: DatabaseManager = db
        self.model_manager: FoundryModelManager = model_manager
        self.config: IngestionConfig = (
            config.model_copy(deep=True) if config is not None else IngestionConfig()
        )
        self.scraper: SafeWebScraper = scraper or SafeWebScraper(config=self.config)
        self.chunker: HierarchicalChunker = HierarchicalChunker(config=self.config)

    def _require_collection(self, collection_id: str) -> None:
        """Verify that the target collection exists in SQLite."""
        if self.db.get_collection(collection_id) is None:
            raise IngestionError(
                f"Target collection '{collection_id}' does not exist.",
                details={"collection_id": collection_id},
            )

    def _summarize_and_tag(self, parsed: ParsedDocument) -> tuple[str, list[str]]:
        """Generate optional LLM summary and up to 5 tags with graceful fallback."""
        if not self.config.enable_llm_summary or not parsed.raw_text.strip():
            return "", []

        excerpt = parsed.raw_text.strip()[:2500]
        messages = [
            {
                "role": "system",
                "content": (
                    "Summarize and tag the document concisely. "
                    "Respond strictly in two lines:\n"
                    "Summary: <1-2 sentence summary>\n"
                    "Tags: <up to 5 comma-separated keywords>"
                ),
            },
            {
                "role": "user",
                "content": f"Title: {parsed.title}\nFilename: {parsed.filename}\n\n{excerpt}",
            },
        ]
        try:
            response = self.model_manager.chat(messages=messages, max_tokens=200)
            return _parse_summary_and_tags(response)
        except Exception as exc:
            logger.warning(
                "LLM summary/tag generation failed for '%s'; continuing without summary: %s",
                parsed.filename,
                exc,
            )
            return "", []

    def _enrich_children(
        self,
        children: list[ChunkRecord],
        parsed: ParsedDocument,
        summary: str,
    ) -> list[ChunkRecord]:
        """Prepend contextual header to each child chunk while preserving raw content."""
        if not self.config.enable_contextual_enrichment or not children:
            return children

        short_summary = summary.strip()[:140] if summary else ""
        enriched: list[ChunkRecord] = []

        for child in children:
            raw_content = child.content
            header_parts = [f"Belge: {parsed.filename}"]
            if child.section_path:
                header_parts.append(f"Bölüm: {child.section_path}")
            if short_summary:
                header_parts.append(f"Özet: {short_summary}")
            prefix = f"[{' | '.join(header_parts)}] "
            new_content = f"{prefix}{raw_content}"

            new_metadata = dict(child.metadata)
            new_metadata["raw_content"] = raw_content
            new_metadata["contextually_enriched"] = True

            enriched.append(
                child.model_copy(
                    update={
                        "content": new_content,
                        "token_count": max(1, len(new_content.split())),
                        "metadata": new_metadata,
                    }
                )
            )
        return enriched

    def _ingest_parsed(
        self,
        parsed: ParsedDocument,
        collection_id: str,
        force: bool,
        start_time: float,
    ) -> IngestionResult:
        """Execute incremental check, chunking, embedding, and FK-safe DB writes."""
        existing = self.db.find_document_by_source(collection_id, parsed.source_path)
        if existing is not None and existing.sha256 == parsed.sha256 and not force:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
            logger.debug(
                "Skipping unchanged document '%s' (sha256=%s)",
                parsed.filename,
                parsed.sha256[:12],
            )
            return IngestionResult(
                collection_id=collection_id,
                processed_files=0,
                skipped_files=1,
                failed_files=0,
                documents_added=0,
                parent_chunks_added=0,
                child_chunks_added=0,
                tabular_tables_added=0,
                duration_ms=elapsed_ms,
            )

        if existing is not None:
            logger.info(
                "Re-indexing changed/forced document '%s' (old_id=%s)",
                parsed.filename,
                existing.id,
            )
            self.db.delete_document(existing.id)

        summary, tags = self._summarize_and_tag(parsed)
        doc_id = _build_document_id(collection_id, parsed.source_path)

        parents, children = self.chunker.chunk_document(
            parsed=parsed,
            document_id=doc_id,
            collection_id=collection_id,
        )

        if self.config.enable_contextual_enrichment and children:
            children = self._enrich_children(children, parsed=parsed, summary=summary)

        child_embeddings: dict[str, np.ndarray] = {}
        if children:
            texts = [child.content for child in children]
            try:
                matrix = self.model_manager.embed(texts)
            except Exception as exc:
                raise IngestionError(
                    f"Failed to embed {len(texts)} child chunks for '{parsed.filename}': {exc}",
                    details={"filename": parsed.filename, "error": str(exc)},
                ) from exc
            for idx, child in enumerate(children):
                child_embeddings[child.id] = matrix[idx]

        doc_record = DocumentRecord(
            id=doc_id,
            collection_id=collection_id,
            source_path=parsed.source_path,
            filename=parsed.filename,
            file_type=parsed.file_type,
            sha256=parsed.sha256,
            byte_size=parsed.byte_size,
            title=parsed.title,
            summary=summary,
            tags=tags,
            metadata=dict(parsed.metadata),
        )

        # Strict FK-safe write order:
        # 1) Document record
        # 2) Parent chunks (parent_id=None)
        # 3) Child chunks referencing parent_id, with BLOB embeddings
        # 4) Tabular datasets
        self.db.upsert_document(doc_record)
        if parents:
            self.db.insert_chunks(parents)
        if children:
            self.db.insert_chunks(children, embeddings=child_embeddings)

        tables_added = 0
        total_tables = len(parsed.tables)
        for idx, table in enumerate(parsed.tables):
            table_name = _build_unique_table_name(
                table=table,
                filename=parsed.filename,
                doc_id=doc_id,
                table_index=idx,
                total_tables=total_tables,
            )
            tab_record = TabularDatasetRecord(
                id=f"{doc_id}_tab_{idx}",
                document_id=doc_id,
                collection_id=collection_id,
                table_name=table_name,
                source_file=parsed.filename,
                sheet_name=table.sheet_name,
                columns=table.columns,
                column_types=table.column_types,
                row_count=table.row_count,
                sample_rows=table.rows[:5],
            )
            self.db.register_tabular_dataset(tab_record, table.rows)
            tables_added += 1

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        logger.info(
            "Ingested '%s' into collection '%s': parents=%d, children=%d, tables=%d (%.1f ms)",
            parsed.filename,
            collection_id,
            len(parents),
            len(children),
            tables_added,
            elapsed_ms,
        )

        return IngestionResult(
            collection_id=collection_id,
            processed_files=1,
            skipped_files=0,
            failed_files=0,
            documents_added=1,
            parent_chunks_added=len(parents),
            child_chunks_added=len(children),
            tabular_tables_added=tables_added,
            duration_ms=elapsed_ms,
        )

    def ingest_file(
        self,
        file_path: Union[str, Path],
        collection_id: str = "default",
        force: bool = False,
    ) -> IngestionResult:
        """Parse and incrementally ingest a single local file."""
        start = time.perf_counter()
        self._require_collection(collection_id)
        parsed = parse_file(
            file_path,
            max_file_size_mb=self.config.max_file_size_mb,
        )
        return self._ingest_parsed(
            parsed=parsed,
            collection_id=collection_id,
            force=force,
            start_time=start,
        )

    def ingest_directory(
        self,
        dir_path: Union[str, Path],
        collection_id: str = "default",
        recursive: bool = True,
        force: bool = False,
    ) -> IngestionResult:
        """Incrementally ingest all supported files in a directory with error isolation."""
        start = time.perf_counter()
        self._require_collection(collection_id)

        root = Path(dir_path)
        if not root.exists() or not root.is_dir():
            raise IngestionError(
                f"Directory does not exist: {root}",
                details={"dir_path": str(root)},
            )

        iterator = root.rglob("*") if recursive else root.iterdir()
        files = sorted(
            p
            for p in iterator
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        aggregate = IngestionResult(collection_id=collection_id)

        for file_path in files:
            try:
                single = self.ingest_file(
                    file_path=file_path,
                    collection_id=collection_id,
                    force=force,
                )
                aggregate.processed_files += single.processed_files
                aggregate.skipped_files += single.skipped_files
                aggregate.failed_files += single.failed_files
                aggregate.documents_added += single.documents_added
                aggregate.parent_chunks_added += single.parent_chunks_added
                aggregate.child_chunks_added += single.child_chunks_added
                aggregate.tabular_tables_added += single.tabular_tables_added
                aggregate.errors.extend(single.errors)
            except (SecurityError, IngestionError, StorageError, FoundryRAGError) as exc:
                aggregate.failed_files += 1
                msg = f"{file_path.name}: {exc.message}"
                aggregate.errors.append(msg)
                logger.warning("Skipping failed file during directory ingest: %s", msg)

        aggregate.duration_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return aggregate

    def ingest_url(
        self,
        url: str,
        collection_id: str = "default",
        force: bool = False,
    ) -> IngestionResult:
        """Safely scrape and incrementally ingest a web page URL."""
        start = time.perf_counter()
        self._require_collection(collection_id)

        # SecurityError propagates directly without suppression.
        page = self.scraper.fetch_and_parse(url)
        parsed = ParsedDocument(
            source_path=page.final_url,
            filename=_url_to_filename(page.final_url),
            file_type=FileType.WEB,
            sha256=page.sha256,
            byte_size=page.byte_size,
            title=page.title,
            raw_text=page.content,
            segments=page.segments,
            tables=[],
            metadata={
                "requested_url": page.url,
                "final_url": page.final_url,
                "content_type": page.content_type,
            },
        )
        return self._ingest_parsed(
            parsed=parsed,
            collection_id=collection_id,
            force=force,
            start_time=start,
        )


__all__ = ["IngestionPipeline"]
