"""Schema-aware read-only SQL Tabular Analyst for CSV/XLSX datasets."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from V4.core.exceptions import StorageError, TabularQueryError
from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import TabularDatasetRecord
from V4.storage.database import DatabaseManager

logger = get_logger(__name__)

_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_SQL_PREFIX_RE = re.compile(r"^\s*(?:sql|query|sorgu)\s*:\s*", flags=re.IGNORECASE)
_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def _tokenize_lower(text: str) -> set[str]:
    """Extract lowercase Unicode word tokens."""
    return set(_TOKEN_RE.findall(text.replace("İ", "i").lower()))


def _clean_generated_sql(raw_output: str) -> str:
    """Extract a clean single SQL statement from raw LLM output."""
    text = raw_output.strip()
    fence = _SQL_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()

    text = _SQL_PREFIX_RE.sub("", text).strip()

    # Locate SELECT or WITH if surrounded by explanatory prose.
    match = re.search(r"\b(SELECT|WITH)\b.+", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        text = match.group(0).strip()

    # Keep only the first statement if trailing prose follows a semicolon.
    if ";" in text:
        first_stmt, _rest = text.split(";", 1)
        text = first_stmt.strip() + ";"

    return text.strip()


def _format_dataset_ddl(dataset: TabularDatasetRecord) -> str:
    """Render a CREATE TABLE DDL and preview rows for LLM schema context."""
    col_defs = ", ".join(
        f"{col} {dataset.column_types.get(col, 'TEXT')}"
        for col in dataset.columns
    )
    ddl = f"CREATE TABLE {dataset.table_name} ({col_defs});"
    sample_preview = json.dumps(
        dataset.sample_rows[:3],
        ensure_ascii=False,
        default=str,
    )
    return (
        f"table_name: {dataset.table_name} (source: {dataset.source_file}, rows: {dataset.row_count})\n"
        f"{ddl}\n"
        f"Sample rows: {sample_preview}"
    )


def _format_rows_answer(
    dataset: TabularDatasetRecord,
    sql: str,
    rows: list[dict[str, Any]],
) -> str:
    """Format tabular SQL query results into a readable summary."""
    if not rows:
        return (
            f"`{dataset.source_file}` ({dataset.table_name}) tablosu üzerinde "
            f"`{sql}` sorgusu çalıştırıldı ancak eşleşen satır bulunamadı."
        )

    columns = list(rows[0].keys())
    header = "| " + " | ".join(str(col) for col in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    preview_rows = rows[:10]
    body_lines = [
        "| "
        + " | ".join(
            str(row.get(col, "")).replace("\n", " ").replace("|", "\\|")
            for col in columns
        )
        + " |"
        for row in preview_rows
    ]
    table_md = "\n".join([header, separator, *body_lines])
    extra_note = (
        f"\n\n*(Toplam {len(rows)} satır döndü; ilk {len(preview_rows)} satır gösteriliyor.)*"
        if len(rows) > len(preview_rows)
        else f"\n\n*(Toplam {len(rows)} satır döndü.)*"
    )
    return (
        f"`{dataset.source_file}` tablosu analiz edildi (`{dataset.table_name}`).\n\n"
        f"{table_md}{extra_note}"
    )


class TabularAnalyst:
    """Schema-aware read-only SQLite analyst for ingested CSV/XLSX tables."""

    def __init__(
        self,
        db: DatabaseManager,
        model_manager: FoundryModelManager,
    ) -> None:
        self.db: DatabaseManager = db
        self.model_manager: FoundryModelManager = model_manager

    def _select_relevant_datasets(
        self,
        query: str,
        datasets: list[TabularDatasetRecord],
    ) -> list[TabularDatasetRecord]:
        """Rank registered tabular datasets by lexical overlap with ``query``."""
        q_tokens = _tokenize_lower(query)
        scored: list[tuple[int, int, TabularDatasetRecord]] = []
        for idx, ds in enumerate(datasets):
            schema_text = " ".join(
                [ds.table_name, ds.source_file, ds.sheet_name or "", *ds.columns]
            )
            ds_tokens = _tokenize_lower(schema_text)
            overlap = len(q_tokens & ds_tokens)
            scored.append((overlap, -idx, ds))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in scored[:3]]

    def generate_sql(
        self,
        query: str,
        datasets: list[TabularDatasetRecord],
    ) -> str:
        """Generate a read-only SQLite SELECT query for ``query`` over ``datasets``.

        Raises:
            TabularQueryError: If ``datasets`` is empty or SQL generation fails.
        """
        if not datasets:
            raise TabularQueryError("No tabular datasets provided for SQL generation.")

        schema_blocks = "\n\n".join(_format_dataset_ddl(ds) for ds in datasets)
        messages = [
            {
                "role": "system",
                "content": (
                    "Generate SQL: Write a single read-only SQLite query (SELECT or WITH ... SELECT) "
                    "using only the provided table schemas. Do not modify data. "
                    "Return only the SQL statement."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Schemas:\n{schema_blocks}\n\n"
                    f"Question: {query}"
                ),
            },
        ]

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=256,
            )
        except Exception as exc:
            raise TabularQueryError(
                f"Failed to generate SQL query: {exc}",
                details={"query": query},
            ) from exc

        cleaned_sql = _clean_generated_sql(raw)
        if not cleaned_sql:
            raise TabularQueryError(
                "Model returned an empty SQL query.",
                details={"query": query, "raw_output": raw[:200]},
            )
        return cleaned_sql

    def execute_sql(
        self,
        sql: str,
        max_rows: int = 100,
    ) -> list[dict[str, Any]]:
        """Execute a strictly validated read-only SQL query via ``DatabaseManager``.

        Raises:
            TabularQueryError: If the SQL violates read-only safety rules or fails execution.
        """
        try:
            return self.db.execute_readonly_sql(sql, max_rows=max_rows)
        except StorageError as exc:
            raise TabularQueryError(
                f"Read-only SQL execution rejected or failed: {exc.message}",
                details={"sql": sql, "storage_details": exc.details},
            ) from exc
        except Exception as exc:
            raise TabularQueryError(
                f"Unexpected error executing tabular SQL: {exc}",
                details={"sql": sql},
            ) from exc

    def execute_sql_safely(
        self,
        sql: str,
        max_rows: int = 100,
    ) -> list[dict[str, Any]]:
        """Alias for ``execute_sql`` enforcing read-only safety with ``TabularQueryError``."""
        return self.execute_sql(sql=sql, max_rows=max_rows)

    def analyze(
        self,
        query: str,
        collection_id: str = "default",
        max_rows: int = 100,
    ) -> tuple[str, Optional[str], Optional[list[dict[str, Any]]]]:
        """Analyze a tabular question end-to-end and return ``(answer, sql, rows)``.

        Returns ``("", None, None)`` if the collection has no registered tables so
        the orchestrator can seamlessly fall back to ``RAG_QA``.
        """
        datasets = self.db.list_tabular_datasets(collection_id=collection_id)
        if not datasets:
            return "", None, None

        ranked_datasets = self._select_relevant_datasets(query, datasets)
        primary = ranked_datasets[0]

        executed_sql: str
        rows: list[dict[str, Any]]

        try:
            generated_sql = self.generate_sql(query, ranked_datasets)
            rows = self.execute_sql(generated_sql, max_rows=max_rows)
            executed_sql = generated_sql
        except TabularQueryError as exc:
            logger.warning(
                "Generated tabular SQL failed (%s); falling back to safe preview query on '%s'.",
                exc.message,
                primary.table_name,
            )
            fallback_limit = min(20, max(1, int(max_rows)))
            executed_sql = f"SELECT * FROM {primary.table_name} LIMIT {fallback_limit};"
            rows = self.execute_sql(executed_sql, max_rows=max_rows)

        answer_text = _format_rows_answer(
            dataset=primary,
            sql=executed_sql,
            rows=rows,
        )
        return answer_text, executed_sql, rows


__all__ = ["TabularAnalyst"]
