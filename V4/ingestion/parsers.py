"""Multi-format document, tabular, and source-code parsers for V4.0 ingestion."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup, Tag

from V4.core.exceptions import IngestionError, SecurityError
from V4.core.logging_utils import get_logger
from V4.core.schemas import FileType

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".pdf",
        ".docx",
        ".csv",
        ".xlsx",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".json",
        ".html",
        ".htm",
    }
)

_EXT_TO_FILE_TYPE: dict[str, FileType] = {
    ".txt": FileType.TEXT,
    ".md": FileType.MARKDOWN,
    ".markdown": FileType.MARKDOWN,
    ".pdf": FileType.PDF,
    ".docx": FileType.DOCX,
    ".csv": FileType.CSV,
    ".xlsx": FileType.XLSX,
    ".py": FileType.PYTHON,
    ".js": FileType.JAVASCRIPT,
    ".jsx": FileType.JAVASCRIPT,
    ".ts": FileType.TYPESCRIPT,
    ".tsx": FileType.TYPESCRIPT,
    ".json": FileType.JSON,
    ".html": FileType.HTML,
    ".htm": FileType.HTML,
}

_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1254", "latin-1")

_TURKISH_ASCII_MAP = str.maketrans(
    {
        "ç": "c",
        "Ç": "c",
        "ğ": "g",
        "Ğ": "g",
        "ı": "i",
        "İ": "i",
        "ö": "o",
        "Ö": "o",
        "ş": "s",
        "Ş": "s",
        "ü": "u",
        "Ü": "u",
    }
)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_JS_DECL_RE = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?"
    r"(?:(async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|class\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|interface\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|type\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|enum\s+([A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>)"
)
_HTML_NOISE_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "nav",
    "footer",
    "header",
    "aside",
    "noscript",
)
_TABLE_TEXT_BATCH_ROWS: int = 25


@dataclass
class ParsedSegment:
    """Structured text segment with provenance metadata."""

    content: str
    section_path: str = ""
    page_number: Optional[int] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedTable:
    """Extracted tabular schema and normalized row payload from CSV/XLSX files."""

    sheet_name: Optional[str]
    suggested_table_name: str
    columns: list[str]
    column_types: dict[str, str]
    rows: list[dict[str, Any]]
    row_count: int


@dataclass
class ParsedDocument:
    """Unified output of all V4 document and web parsers."""

    source_path: str
    filename: str
    file_type: FileType
    sha256: str
    byte_size: int
    title: str
    raw_text: str
    segments: list[ParsedSegment]
    tables: list[ParsedTable] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def detect_file_type(path: Union[str, Path]) -> FileType:
    """Detect ``FileType`` from a file path's extension."""
    ext = Path(path).suffix.lower()
    return _EXT_TO_FILE_TYPE.get(ext, FileType.OTHER)


def compute_sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: Union[str, Path]) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file on disk."""
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestionError(
            f"File not found for SHA-256 calculation: {file_path}",
            details={"path": str(file_path)},
        )
    hasher = hashlib.sha256()
    try:
        with file_path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                hasher.update(chunk)
    except OSError as exc:
        raise IngestionError(
            f"Failed to read file for SHA-256 calculation: {file_path}",
            details={"path": str(file_path), "error": str(exc)},
        ) from exc
    return hasher.hexdigest()


def decode_text_bytes(data: bytes, preferred_encoding: Optional[str] = None) -> str:
    """Decode bytes into text using UTF-8 / Turkish-friendly fallback chain."""
    encodings: list[str] = []
    if preferred_encoding:
        encodings.append(preferred_encoding)
    for enc in _TEXT_ENCODINGS:
        if enc not in encodings:
            encodings.append(enc)

    for enc in encodings:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("latin-1", errors="replace")


def sanitize_table_name(
    stem: str,
    sheet_name: Optional[str] = None,
    suffix: str = "",
) -> str:
    """Build a safe SQLite table identifier prefixed with ``tab_``."""
    parts = [stem]
    if sheet_name:
        parts.append(sheet_name)
    if suffix:
        parts.append(suffix)

    raw = "_".join(parts).translate(_TURKISH_ASCII_MAP).lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "dataset"
    if not cleaned.startswith("tab_"):
        cleaned = f"tab_{cleaned}"
    return cleaned[:60].rstrip("_") or "tab_dataset"


def _normalize_cell_value(value: Any) -> Any:
    """Convert pandas/NumPy cell values into SQLite/JSON-safe Python primitives."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.bool_, bool)):
        return int(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        val = float(value)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (int, float, str)):
        return value
    return str(value)


def _infer_column_type(series: pd.Series) -> str:
    """Infer SQLite logical column type (INTEGER, REAL, TEXT) from a pandas Series."""
    non_null = series.dropna()
    if non_null.empty:
        return "TEXT"
    if pd.api.types.is_bool_dtype(non_null):
        return "INTEGER"
    if pd.api.types.is_integer_dtype(non_null):
        return "INTEGER"
    if pd.api.types.is_float_dtype(non_null):
        return "REAL"
    return "TEXT"


def _dataframe_to_parsed_table(
    df: pd.DataFrame,
    stem: str,
    sheet_name: Optional[str] = None,
) -> ParsedTable:
    """Convert a pandas DataFrame into a ``ParsedTable`` with schema and clean rows."""
    columns: list[str] = []
    seen_cols: set[str] = set()
    for idx, col in enumerate(df.columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"col_{idx + 1}"
        base = name
        dup = 2
        while name.lower() in seen_cols:
            name = f"{base}_{dup}"
            dup += 1
        seen_cols.add(name.lower())
        columns.append(name)

    renamed_df = df.copy()
    renamed_df.columns = columns

    column_types: dict[str, str] = {
        col: _infer_column_type(renamed_df[col]) for col in columns
    }

    rows: list[dict[str, Any]] = []
    for record in renamed_df.to_dict(orient="records"):
        rows.append(
            {col: _normalize_cell_value(record.get(col)) for col in columns}
        )

    return ParsedTable(
        sheet_name=sheet_name,
        suggested_table_name=sanitize_table_name(stem, sheet_name=sheet_name),
        columns=columns,
        column_types=column_types,
        rows=rows,
        row_count=len(rows),
    )


def _table_to_text_segments(
    table: ParsedTable,
    section_path: str,
) -> list[ParsedSegment]:
    """Render a ``ParsedTable`` into searchable text segments with 1-based line ranges."""
    schema_cols = ", ".join(
        f"{col} ({table.column_types.get(col, 'TEXT')})" for col in table.columns
    )
    header_summary = (
        f"{section_path} | Rows: {table.row_count} | Columns: {schema_cols}"
    )

    if not table.rows:
        return [
            ParsedSegment(
                content=header_summary,
                section_path=section_path,
                line_start=1,
                line_end=1,
                metadata={"table_name": table.suggested_table_name},
            )
        ]

    segments: list[ParsedSegment] = []
    total_rows = len(table.rows)
    for start_idx in range(0, total_rows, _TABLE_TEXT_BATCH_ROWS):
        batch = table.rows[start_idx : start_idx + _TABLE_TEXT_BATCH_ROWS]
        lines: list[str] = []
        if start_idx == 0:
            lines.append(header_summary)
        for offset, row in enumerate(batch):
            row_num = start_idx + offset + 1
            kv_pairs = " | ".join(
                f"{col}: {'' if row.get(col) is None else row.get(col)}"
                for col in table.columns
            )
            lines.append(f"Row {row_num}: {kv_pairs}")

        line_start = 1 if start_idx == 0 else start_idx + 2
        line_end = start_idx + len(batch) + 1
        segments.append(
            ParsedSegment(
                content="\n".join(lines),
                section_path=section_path,
                line_start=line_start,
                line_end=line_end,
                metadata={
                    "table_name": table.suggested_table_name,
                    "sheet_name": table.sheet_name,
                },
            )
        )
    return segments


def _is_heading_like_txt_line(line: str) -> bool:
    """Heuristic for short heading-like lines in plain text files."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if stripped.endswith(":"):
        return True
    if stripped.endswith("?") and len(stripped.split()) <= 12:
        return True
    return False


def _parse_txt(text: str, stem: str) -> tuple[str, list[ParsedSegment]]:
    """Parse plain text into paragraph segments with 1-based line ranges."""
    lines = text.splitlines()
    segments: list[ParsedSegment] = []
    current_section = ""
    title = stem

    para_lines: list[str] = []
    para_start: Optional[int] = None
    para_end: Optional[int] = None

    def flush() -> None:
        nonlocal current_section, title, para_lines, para_start, para_end
        if not para_lines or para_start is None or para_end is None:
            para_lines = []
            para_start = None
            para_end = None
            return

        first_line = para_lines[0].strip()
        if _is_heading_like_txt_line(first_line):
            current_section = first_line.rstrip(":").strip()
            if title == stem:
                title = current_section

        content = "\n".join(para_lines).strip()
        if content:
            segments.append(
                ParsedSegment(
                    content=content,
                    section_path=current_section,
                    line_start=para_start,
                    line_end=para_end,
                )
            )
        para_lines = []
        para_start = None
        para_end = None

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line.strip():
            flush()
            continue
        if para_start is None:
            para_start = line_no
        para_end = line_no
        para_lines.append(raw_line.rstrip())

    flush()
    return title, segments


def _parse_markdown(text: str, stem: str) -> tuple[str, list[ParsedSegment]]:
    """Parse Markdown preserving heading hierarchy (``H1 > H2 > H3``) and line ranges."""
    lines = text.splitlines()
    heading_stack: list[tuple[int, str]] = []
    segments: list[ParsedSegment] = []
    title = stem

    buf_lines: list[str] = []
    buf_start: Optional[int] = None
    buf_end: Optional[int] = None
    in_fence = False

    def current_section_path() -> str:
        return " > ".join(h_text for _, h_text in heading_stack)

    def flush() -> None:
        nonlocal buf_lines, buf_start, buf_end
        if not buf_lines or buf_start is None or buf_end is None:
            buf_lines = []
            buf_start = None
            buf_end = None
            return
        content = "\n".join(buf_lines).strip()
        if content:
            segments.append(
                ParsedSegment(
                    content=content,
                    section_path=current_section_path(),
                    line_start=buf_start,
                    line_end=buf_end,
                )
            )
        buf_lines = []
        buf_start = None
        buf_end = None

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence

        heading_match = None if in_fence else _MD_HEADING_RE.match(raw_line)
        if heading_match:
            flush()
            level = len(heading_match.group(1))
            heading_text = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            if title == stem and (level == 1 or not segments):
                title = heading_text
            buf_start = line_no
            buf_end = line_no
            buf_lines = [raw_line.rstrip()]
            continue

        if not stripped and not buf_lines:
            continue
        if buf_start is None:
            buf_start = line_no
        buf_end = line_no
        buf_lines.append(raw_line.rstrip())

    flush()
    return title, segments


def _parse_pdf(data: bytes, stem: str) -> tuple[str, list[ParsedSegment], str]:
    """Parse PDF page-by-page using ``pypdf.PdfReader``."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(
            f"Failed to parse PDF document '{stem}': {exc}",
            details={"error": str(exc)},
        ) from exc

    meta_title = ""
    try:
        if reader.metadata and getattr(reader.metadata, "title", None):
            meta_title = str(reader.metadata.title).strip()
    except Exception:
        meta_title = ""

    title = meta_title or stem
    segments: list[ParsedSegment] = []
    raw_parts: list[str] = []

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            page_text = (page.extract_text() or "").strip()
        except Exception as exc:
            logger.warning(
                "Skipping unreadable PDF page %d in '%s': %s",
                page_num,
                stem,
                exc,
            )
            continue
        if not page_text:
            continue
        raw_parts.append(page_text)
        segments.append(
            ParsedSegment(
                content=page_text,
                section_path=f"Page {page_num}",
                page_number=page_num,
            )
        )

    return title, segments, "\n\n".join(raw_parts)


def _parse_docx(data: bytes, stem: str) -> tuple[str, list[ParsedSegment], str]:
    """Parse DOCX paragraphs, heading hierarchy, and tables in document order."""
    try:
        from docx import Document as DocxDocument
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise IngestionError(
            f"Failed to parse DOCX document '{stem}': {exc}",
            details={"error": str(exc)},
        ) from exc

    title = ""
    try:
        if doc.core_properties and doc.core_properties.title:
            title = str(doc.core_properties.title).strip()
    except Exception:
        title = ""

    heading_stack: list[tuple[int, str]] = []
    segments: list[ParsedSegment] = []
    raw_parts: list[str] = []

    def current_section() -> str:
        return " > ".join(text for _, text in heading_stack)

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            heading_match = re.match(r"^Heading\s+(\d+)$", style_name, flags=re.IGNORECASE)
            if style_name.lower() == "title":
                if not title:
                    title = text
                heading_stack = [(0, text)]
                raw_parts.append(text)
                segments.append(
                    ParsedSegment(
                        content=text,
                        section_path=current_section(),
                        metadata={"style": style_name},
                    )
                )
            elif heading_match:
                level = int(heading_match.group(1))
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                if not title and level == 1:
                    title = text
                raw_parts.append(text)
                segments.append(
                    ParsedSegment(
                        content=text,
                        section_path=current_section(),
                        metadata={"style": style_name},
                    )
                )
            else:
                raw_parts.append(text)
                segments.append(
                    ParsedSegment(
                        content=text,
                        section_path=current_section(),
                        metadata={"style": style_name},
                    )
                )
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            table_lines: list[str] = []
            for row in tbl.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                if any(cells):
                    table_lines.append(" | ".join(cells))
            if table_lines:
                table_text = "\n".join(table_lines)
                raw_parts.append(table_text)
                sec = current_section()
                table_sec = f"{sec} > Table" if sec else "Table"
                segments.append(
                    ParsedSegment(
                        content=table_text,
                        section_path=table_sec,
                        metadata={"element_type": "table"},
                    )
                )

    return title or stem, segments, "\n\n".join(raw_parts)


def _parse_csv(
    data: bytes,
    stem: str,
) -> tuple[str, list[ParsedSegment], list[ParsedTable], str]:
    """Parse CSV into both a ``ParsedTable`` and searchable text segments."""
    df: Optional[pd.DataFrame] = None
    last_error: Optional[Exception] = None
    for enc in _TEXT_ENCODINGS:
        try:
            df = pd.read_csv(io.BytesIO(data), encoding=enc)
            break
        except (UnicodeDecodeError, LookupError) as exc:
            last_error = exc
            continue
        except Exception as exc:
            raise IngestionError(
                f"Failed to parse CSV file '{stem}': {exc}",
                details={"error": str(exc)},
            ) from exc

    if df is None:
        raise IngestionError(
            f"Failed to decode CSV file '{stem}': {last_error}",
            details={"error": str(last_error)},
        )

    table = _dataframe_to_parsed_table(df, stem=stem, sheet_name=None)
    section_path = f"Table: {stem}"
    segments = _table_to_text_segments(table, section_path=section_path)
    raw_text = "\n\n".join(seg.content for seg in segments)
    return stem, segments, [table], raw_text


def _parse_xlsx(
    data: bytes,
    stem: str,
) -> tuple[str, list[ParsedSegment], list[ParsedTable], str]:
    """Parse multi-sheet XLSX workbook using ``openpyxl``."""
    try:
        excel = pd.ExcelFile(io.BytesIO(data), engine="openpyxl")
    except Exception as exc:
        raise IngestionError(
            f"Failed to open XLSX workbook '{stem}': {exc}",
            details={"error": str(exc)},
        ) from exc

    tables: list[ParsedTable] = []
    segments: list[ParsedSegment] = []

    for sheet_name in excel.sheet_names:
        try:
            df = excel.parse(sheet_name)
        except Exception as exc:
            raise IngestionError(
                f"Failed to read sheet '{sheet_name}' in '{stem}': {exc}",
                details={"sheet_name": sheet_name, "error": str(exc)},
            ) from exc

        if df.empty and len(df.columns) == 0:
            continue
        df_clean = df.dropna(how="all")
        if df_clean.empty and len(df_clean.columns) == 0:
            continue

        table = _dataframe_to_parsed_table(df_clean, stem=stem, sheet_name=str(sheet_name))
        tables.append(table)
        sheet_segments = _table_to_text_segments(
            table,
            section_path=f"Sheet: {sheet_name}",
        )
        segments.extend(sheet_segments)

    raw_text = "\n\n".join(seg.content for seg in segments)
    return stem, segments, tables, raw_text


def _parse_python(text: str, stem: str) -> tuple[str, list[ParsedSegment]]:
    """Parse Python source code via ``ast.parse`` with line-based fallback."""
    lines = text.splitlines()
    if not lines:
        return stem, []

    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        logger.warning(
            "Python AST parse failed for '%s' (%s); falling back to line blocks.",
            stem,
            exc,
        )
        return _parse_code_line_fallback(lines, stem=stem, default_section="module")

    spans: list[tuple[int, int, str]] = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno
            if getattr(node, "decorator_list", None):
                start = min(start, min(d.lineno for d in node.decorator_list))
            end = getattr(node, "end_lineno", None) or start
            if isinstance(node, ast.ClassDef):
                label = f"class {node.name}"
            elif isinstance(node, ast.AsyncFunctionDef):
                label = f"async def {node.name}"
            else:
                label = f"def {node.name}"
            spans.append((start, end, label))

    spans.sort(key=lambda item: item[0])
    segments: list[ParsedSegment] = []
    cursor = 1

    def emit_module_gap(gap_start: int, gap_end: int) -> None:
        if gap_start > gap_end:
            return
        slice_lines = lines[gap_start - 1 : gap_end]
        # Trim leading/trailing blank lines while preserving exact 1-based line numbers.
        first_non_blank: Optional[int] = None
        last_non_blank: Optional[int] = None
        for idx, ln in enumerate(slice_lines):
            if ln.strip():
                if first_non_blank is None:
                    first_non_blank = idx
                last_non_blank = idx
        if first_non_blank is None or last_non_blank is None:
            return
        actual_start = gap_start + first_non_blank
        actual_end = gap_start + last_non_blank
        content = "\n".join(lines[actual_start - 1 : actual_end])
        if content.strip():
            segments.append(
                ParsedSegment(
                    content=content,
                    section_path="module",
                    line_start=actual_start,
                    line_end=actual_end,
                )
            )

    for start, end, label in spans:
        emit_module_gap(cursor, start - 1)
        block = "\n".join(lines[start - 1 : end])
        if block.strip():
            segments.append(
                ParsedSegment(
                    content=block,
                    section_path=label,
                    line_start=start,
                    line_end=end,
                )
            )
        cursor = max(cursor, end + 1)

    emit_module_gap(cursor, len(lines))
    return stem, segments


def _parse_code_line_fallback(
    lines: list[str],
    stem: str,
    default_section: str = "module",
    block_size: int = 40,
) -> tuple[str, list[ParsedSegment]]:
    """Safe line-based code segmenter when AST parsing is unavailable."""
    segments: list[ParsedSegment] = []
    total = len(lines)
    for start_idx in range(0, total, block_size):
        chunk_lines = lines[start_idx : start_idx + block_size]
        content = "\n".join(chunk_lines).strip()
        if content:
            segments.append(
                ParsedSegment(
                    content=content,
                    section_path=default_section,
                    line_start=start_idx + 1,
                    line_end=min(total, start_idx + len(chunk_lines)),
                )
            )
    return stem, segments


def _parse_js_ts(text: str, stem: str) -> tuple[str, list[ParsedSegment]]:
    """Parse JavaScript/TypeScript source into top-level declaration segments."""
    lines = text.splitlines()
    if not lines:
        return stem, []

    boundaries: list[tuple[int, str]] = []
    brace_depth = 0
    for line_no, raw_line in enumerate(lines, start=1):
        if brace_depth == 0:
            match = _JS_DECL_RE.match(raw_line)
            if match:
                async_kw, fn_name, cls_name, iface_name, type_name, enum_name, var_name = (
                    match.groups()
                )
                if fn_name:
                    prefix = "async function" if async_kw else "function"
                    label = f"{prefix} {fn_name}"
                elif cls_name:
                    label = f"class {cls_name}"
                elif iface_name:
                    label = f"interface {iface_name}"
                elif type_name:
                    label = f"type {type_name}"
                elif enum_name:
                    label = f"enum {enum_name}"
                elif var_name:
                    label = f"const {var_name}"
                else:
                    label = "module"
                boundaries.append((line_no, label))
        brace_depth = max(0, brace_depth + raw_line.count("{") - raw_line.count("}"))

    if not boundaries:
        return _parse_code_line_fallback(lines, stem=stem, default_section="module")

    segments: list[ParsedSegment] = []
    first_start = boundaries[0][0]
    if first_start > 1:
        preamble = "\n".join(lines[: first_start - 1]).strip()
        if preamble:
            segments.append(
                ParsedSegment(
                    content=preamble,
                    section_path="module",
                    line_start=1,
                    line_end=first_start - 1,
                )
            )

    for idx, (start_line, label) in enumerate(boundaries):
        end_line = (
            boundaries[idx + 1][0] - 1 if idx + 1 < len(boundaries) else len(lines)
        )
        while end_line >= start_line and not lines[end_line - 1].strip():
            end_line -= 1
        if end_line < start_line:
            continue
        content = "\n".join(lines[start_line - 1 : end_line]).strip()
        if content:
            segments.append(
                ParsedSegment(
                    content=content,
                    section_path=label,
                    line_start=start_line,
                    line_end=end_line,
                )
            )

    return stem, segments


def _parse_json(text: str, stem: str) -> tuple[str, list[ParsedSegment]]:
    """Parse JSON file into top-level key segments with line ranges."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise IngestionError(
            f"Invalid JSON in '{stem}': {exc}",
            details={"error": str(exc)},
        ) from exc

    segments: list[ParsedSegment] = []
    if isinstance(parsed, dict) and parsed:
        raw_lines = text.splitlines()
        cursor_line = 1
        for key, value in parsed.items():
            formatted = json.dumps({key: value}, ensure_ascii=False, indent=2)
            # Best-effort line matching in raw source; fallback to formatted line count.
            key_token = json.dumps(key, ensure_ascii=False)
            found_line: Optional[int] = None
            for idx in range(cursor_line - 1, len(raw_lines)):
                if key_token in raw_lines[idx]:
                    found_line = idx + 1
                    break
            line_count = max(1, len(formatted.splitlines()))
            line_start = found_line if found_line is not None else cursor_line
            line_end = min(max(len(raw_lines), line_start + line_count - 1), line_start + line_count - 1)
            cursor_line = line_end + 1
            segments.append(
                ParsedSegment(
                    content=formatted,
                    section_path=f"json.{key}",
                    line_start=line_start,
                    line_end=line_end,
                )
            )
    else:
        formatted = json.dumps(parsed, ensure_ascii=False, indent=2)
        total_lines = max(1, len(formatted.splitlines()))
        if formatted.strip():
            segments.append(
                ParsedSegment(
                    content=formatted,
                    section_path="json",
                    line_start=1,
                    line_end=total_lines,
                )
            )

    return stem, segments


def parse_html_segments(
    html_text: str,
    fallback_title: str = "",
) -> tuple[str, list[ParsedSegment], str]:
    """Strip boilerplate HTML tags and extract heading-aware ``ParsedSegment`` list.

    Shared by both local HTML file parsing and ``SafeWebScraper``.
    """
    soup = BeautifulSoup(html_text, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for noise_tag in soup.find_all(_HTML_NOISE_TAGS):
        noise_tag.decompose()

    root: Tag = soup.body if soup.body is not None else soup

    heading_stack: list[tuple[int, str]] = []
    segments: list[ParsedSegment] = []
    current_texts: list[str] = []

    def current_section() -> str:
        return " > ".join(h_text for _, h_text in heading_stack)

    def flush() -> None:
        nonlocal current_texts
        if not current_texts:
            return
        combined = "\n".join(current_texts).strip()
        if combined:
            segments.append(
                ParsedSegment(
                    content=combined,
                    section_path=current_section(),
                )
            )
        current_texts = []

    heading_tags = {"h1", "h2", "h3", "h4"}
    block_tags = {"p", "li", "pre", "blockquote", "tr", "dt", "dd"}

    for elem in root.descendants:
        if not isinstance(elem, Tag):
            continue
        name = (elem.name or "").lower()
        if name in heading_tags:
            text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
            if not text:
                continue
            flush()
            level = int(name[1])
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            if not title and level == 1:
                title = text
            current_texts.append(text)
        elif name in block_tags:
            # Avoid duplicating nested block elements (e.g. <p> inside <li>).
            if elem.find(list(block_tags | heading_tags)) is not None:
                continue
            text = re.sub(r"\s+", " ", elem.get_text(" ", strip=True)).strip()
            if text:
                current_texts.append(text)

    flush()

    if not segments:
        fallback_text = re.sub(
            r"\n{3,}", "\n\n", root.get_text("\n", strip=True)
        ).strip()
        if fallback_text:
            segments.append(
                ParsedSegment(
                    content=fallback_text,
                    section_path=title or fallback_title,
                )
            )

    clean_text = "\n\n".join(seg.content for seg in segments)
    return title or fallback_title, segments, clean_text


def parse_file(
    file_path: Union[str, Path],
    max_file_size_mb: int = 25,
) -> ParsedDocument:
    """Parse a local file into a structured ``ParsedDocument``.

    Args:
        file_path: Path to the local document.
        max_file_size_mb: Maximum allowed file size in megabytes.

    Returns:
        ``ParsedDocument`` with segments, optional tables, and SHA-256 hash.

    Raises:
        SecurityError: If file size exceeds ``max_file_size_mb``.
        IngestionError: If file is missing, unreadable, unsupported, or corrupted.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise IngestionError(
            f"File does not exist or is not a regular file: {path}",
            details={"path": str(path)},
        )

    try:
        byte_size = path.stat().st_size
    except OSError as exc:
        raise IngestionError(
            f"Unable to stat file: {path}",
            details={"path": str(path), "error": str(exc)},
        ) from exc

    max_bytes = int(max_file_size_mb) * 1024 * 1024
    if byte_size > max_bytes:
        raise SecurityError(
            f"File '{path.name}' ({byte_size} bytes) exceeds maximum allowed size "
            f"of {max_file_size_mb} MB ({max_bytes} bytes).",
            details={
                "path": str(path),
                "byte_size": byte_size,
                "max_bytes": max_bytes,
            },
        )

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            f"Unsupported file extension '{ext}' for file '{path.name}'.",
            details={"path": str(path), "extension": ext},
        )

    file_type = detect_file_type(path)
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise IngestionError(
            f"Failed to read file '{path}': {exc}",
            details={"path": str(path), "error": str(exc)},
        ) from exc

    sha256 = compute_sha256_bytes(raw_bytes)
    normalized_source = str(path.resolve())
    stem = path.stem
    tables: list[ParsedTable] = []

    if file_type == FileType.TEXT:
        raw_text = decode_text_bytes(raw_bytes)
        title, segments = _parse_txt(raw_text, stem=stem)
    elif file_type == FileType.MARKDOWN:
        raw_text = decode_text_bytes(raw_bytes)
        title, segments = _parse_markdown(raw_text, stem=stem)
    elif file_type == FileType.PDF:
        title, segments, raw_text = _parse_pdf(raw_bytes, stem=stem)
    elif file_type == FileType.DOCX:
        title, segments, raw_text = _parse_docx(raw_bytes, stem=stem)
    elif file_type == FileType.CSV:
        title, segments, tables, raw_text = _parse_csv(raw_bytes, stem=stem)
    elif file_type == FileType.XLSX:
        title, segments, tables, raw_text = _parse_xlsx(raw_bytes, stem=stem)
    elif file_type == FileType.PYTHON:
        raw_text = decode_text_bytes(raw_bytes)
        title, segments = _parse_python(raw_text, stem=stem)
    elif file_type in (FileType.JAVASCRIPT, FileType.TYPESCRIPT):
        raw_text = decode_text_bytes(raw_bytes)
        title, segments = _parse_js_ts(raw_text, stem=stem)
    elif file_type == FileType.JSON:
        raw_text = decode_text_bytes(raw_bytes)
        title, segments = _parse_json(raw_text, stem=stem)
    elif file_type == FileType.HTML:
        html_raw = decode_text_bytes(raw_bytes)
        title, segments, raw_text = parse_html_segments(html_raw, fallback_title=stem)
    else:
        raise IngestionError(
            f"No parser registered for file type '{file_type.value}'.",
            details={"path": str(path), "file_type": file_type.value},
        )

    logger.debug(
        "Parsed file '%s' (type=%s, segments=%d, tables=%d, bytes=%d)",
        path.name,
        file_type.value,
        len(segments),
        len(tables),
        byte_size,
    )

    return ParsedDocument(
        source_path=normalized_source,
        filename=path.name,
        file_type=file_type,
        sha256=sha256,
        byte_size=byte_size,
        title=title or stem,
        raw_text=raw_text,
        segments=segments,
        tables=tables,
        metadata={"extension": ext},
    )


__all__ = [
    "ParsedSegment",
    "ParsedTable",
    "ParsedDocument",
    "SUPPORTED_EXTENSIONS",
    "detect_file_type",
    "compute_sha256_bytes",
    "compute_sha256_file",
    "decode_text_bytes",
    "sanitize_table_name",
    "parse_html_segments",
    "parse_file",
]
