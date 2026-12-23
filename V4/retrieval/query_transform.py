"""Query transformation utilities: conversational rewrite, multi-query, and HyDE."""

from __future__ import annotations

import re
from typing import Optional

from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager

logger = get_logger(__name__)

_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s*")
_REWRITE_LABEL_RE = re.compile(
    r"^\s*(?:rewritten\s+query|standalone\s+query|query|soru)\s*:\s*",
    flags=re.IGNORECASE,
)


def _clean_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim leading/trailing spaces."""
    return re.sub(r"\s+", " ", text).strip()


def _norm_key(text: str) -> str:
    """Case-insensitive Turkish-safe deduplication key."""
    return _clean_whitespace(text).replace("İ", "i").lower()


class QueryRewriter:
    """Rewrite follow-up questions into standalone search queries using chat history."""

    def __init__(self, model_manager: FoundryModelManager) -> None:
        self.model_manager: FoundryModelManager = model_manager

    def rewrite(
        self,
        query: str,
        history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """Rewrite a follow-up query into a self-contained search query.

        When ``history`` is empty or ``None``, returns the cleaned original query
        without invoking the LLM.
        """
        cleaned = _clean_whitespace(query)
        if not cleaned or not history:
            return cleaned

        recent = history[-6:]
        history_lines: list[str] = []
        for turn in recent:
            role = str(turn.get("role", "user")).strip().upper()
            content = _clean_whitespace(str(turn.get("content", "")))
            if content:
                history_lines.append(f"{role}: {content[:300]}")

        if not history_lines:
            return cleaned

        history_block = "\n".join(history_lines)
        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the follow-up user question into a single standalone search query "
                    "using the conversation history. Output only the single cleaned query."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Conversation History:\n{history_block}\n\n"
                    f"Query: {cleaned}"
                ),
            },
        ]

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=128,
            )
            first_line = next(
                (line.strip() for line in raw.splitlines() if line.strip()),
                "",
            )
            candidate = _REWRITE_LABEL_RE.sub("", first_line).strip().strip("\"'")
            candidate = _clean_whitespace(candidate)
            return candidate if candidate else cleaned
        except Exception as exc:
            logger.warning(
                "QueryRewriter failed; falling back to original query: %s",
                exc,
            )
            return cleaned


class MultiQueryGenerator:
    """Generate diverse alternative search queries for improved retrieval recall."""

    def __init__(self, model_manager: FoundryModelManager) -> None:
        self.model_manager: FoundryModelManager = model_manager

    def generate(self, query: str, num_variants: int = 2) -> list[str]:
        """Return ``[original_query, ...unique_variants]`` with up to ``num_variants`` extras."""
        cleaned = _clean_whitespace(query)
        if not cleaned:
            return []
        if num_variants <= 0:
            return [cleaned]

        messages = [
            {
                "role": "system",
                "content": (
                    f"Generate {num_variants} concise alternative queries (multi-query) "
                    "for searching a knowledge base. Return one query per line without numbering."
                ),
            },
            {
                "role": "user",
                "content": f"Query: {cleaned}",
            },
        ]

        results: list[str] = [cleaned]
        seen: set[str] = {_norm_key(cleaned)}

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.2,
                max_tokens=160,
            )
            for raw_line in raw.splitlines():
                candidate = _LIST_PREFIX_RE.sub("", raw_line).strip().strip("\"'")
                candidate = _clean_whitespace(candidate)
                if not candidate:
                    continue
                key = _norm_key(candidate)
                if key in seen:
                    continue
                seen.add(key)
                results.append(candidate)
                if len(results) >= 1 + num_variants:
                    break
        except Exception as exc:
            logger.warning(
                "MultiQueryGenerator failed; returning original query only: %s",
                exc,
            )
            return [cleaned]

        return results


class HyDEGenerator:
    """Generate a Hypothetical Document Embedding (HyDE) passage for dense retrieval."""

    def __init__(self, model_manager: FoundryModelManager) -> None:
        self.model_manager: FoundryModelManager = model_manager

    def generate(self, query: str) -> str:
        """Produce a concise hypothetical document passage answering ``query``."""
        cleaned = _clean_whitespace(query)
        if not cleaned:
            return ""

        messages = [
            {
                "role": "system",
                "content": (
                    "HyDE: Write a short, factual hypothetical document paragraph (2-3 sentences) "
                    "that directly addresses the user question for dense retrieval."
                ),
            },
            {
                "role": "user",
                "content": f"Query: {cleaned}",
            },
        ]

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=200,
            )
            passage = _clean_whitespace(raw)
            return passage if passage else cleaned
        except Exception as exc:
            logger.warning(
                "HyDEGenerator failed; falling back to original query: %s",
                exc,
            )
            return cleaned


__all__ = [
    "QueryRewriter",
    "MultiQueryGenerator",
    "HyDEGenerator",
]
