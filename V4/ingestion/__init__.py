"""Public API surface for the V4.0 ingestion layer."""

from V4.ingestion.chunker import HierarchicalChunker
from V4.ingestion.parsers import (
    SUPPORTED_EXTENSIONS,
    ParsedDocument,
    ParsedSegment,
    ParsedTable,
    compute_sha256_bytes,
    compute_sha256_file,
    detect_file_type,
    parse_file,
)
from V4.ingestion.pipeline import IngestionPipeline
from V4.ingestion.web_scraper import SafeWebScraper, ScrapedPage

__all__ = [
    "ParsedSegment",
    "ParsedTable",
    "ParsedDocument",
    "SUPPORTED_EXTENSIONS",
    "detect_file_type",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "parse_file",
    "ScrapedPage",
    "SafeWebScraper",
    "HierarchicalChunker",
    "IngestionPipeline",
]
