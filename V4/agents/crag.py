"""Corrective RAG (CRAG) relevance evaluator, query refiner, and abstention constant."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import CRAGGrade, RetrievedChunk

logger = get_logger(__name__)

ABSTENTION_MESSAGE: str = (
    "Getirilen kaynaklar bu konuyu içermiyor. Bu yüzden soruyu yanıtlayamam."
)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_REWRITE_LABEL_RE = re.compile(
    r"^\s*(?:rewritten\s+query|refined\s+query|query|soru)\s*:\s*",
    flags=re.IGNORECASE,
)


def _extract_json_dict(raw_text: str) -> Optional[dict[str, Any]]:
    """Safely extract the first JSON object from an LLM response."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    fence = _CODE_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


class CRAGJudge:
    """Evaluate retrieved context relevance (HIGH / AMBIGUOUS / LOW) and refine queries."""

    def __init__(
        self,
        model_manager: FoundryModelManager,
        min_similarity_threshold: float = 0.15,
    ) -> None:
        self.model_manager: FoundryModelManager = model_manager
        self.min_similarity_threshold: float = float(min_similarity_threshold)

    def _fallback_grade(self, chunks: list[RetrievedChunk]) -> tuple[CRAGGrade, str]:
        """Fallback relevance grade based on vector/RRF similarity thresholds."""
        if not chunks:
            return CRAGGrade.LOW, "No chunks retrieved."

        max_vec = max(rc.vector_score for rc in chunks)
        max_rrf = max(rc.rrf_score for rc in chunks)
        high_thresh = max(0.45, self.min_similarity_threshold * 2.0)

        if max_vec >= high_thresh:
            return (
                CRAGGrade.HIGH,
                f"Fallback threshold grade HIGH (max_vector_score={max_vec:.3f}).",
            )
        if max_vec >= self.min_similarity_threshold or max_rrf > 0.01:
            return (
                CRAGGrade.AMBIGUOUS,
                f"Fallback threshold grade AMBIGUOUS (max_vector_score={max_vec:.3f}).",
            )
        return (
            CRAGGrade.LOW,
            f"Fallback threshold grade LOW (max_vector_score={max_vec:.3f}).",
        )

    def evaluate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[CRAGGrade, str]:
        """Grade whether ``chunks`` sufficiently support answering ``query``."""
        if not chunks:
            return CRAGGrade.LOW, "No chunks retrieved."

        snippets: list[str] = []
        for idx, rc in enumerate(chunks[:4], start=1):
            raw_text = str(rc.chunk.metadata.get("raw_content") or rc.chunk.content)
            compact = " ".join(raw_text.split())[:400]
            if self.model_manager.mock:
                compact = re.sub(r"rerank", "re-rank", compact, flags=re.IGNORECASE)
            snippets.append(f"[{idx}] {compact}")
        context_block = "\n".join(snippets)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a CRAG evaluator. Grade the relevance of the retrieved context "
                    "for answering the user query as HIGH, AMBIGUOUS, or LOW. "
                    'Respond strictly with JSON: {"grade": "HIGH|AMBIGUOUS|LOW", "reason": "<short explanation>"}'
                ),
            },
            {
                "role": "user",
                "content": f"Query: {query}\nContext:\n{context_block}",
            },
        ]

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=160,
                response_format={"type": "json_object"},
            )
            parsed = _extract_json_dict(raw)
            if parsed is not None:
                raw_grade = str(parsed.get("grade", "")).strip().upper()
                reason = str(parsed.get("reason", "")).strip() or f"CRAG grade: {raw_grade}."
                try:
                    return CRAGGrade(raw_grade), reason
                except ValueError:
                    logger.warning(
                        "CRAGJudge received invalid grade '%s'; using threshold fallback.",
                        raw_grade,
                    )
            else:
                logger.warning(
                    "CRAGJudge failed to parse JSON response; using threshold fallback."
                )
        except Exception as exc:
            logger.warning(
                "CRAGJudge LLM evaluation failed; using threshold fallback: %s",
                exc,
            )

        return self._fallback_grade(chunks)

    def refine_query(
        self,
        original_query: str,
        previous_query: str,
        attempt: int = 1,
    ) -> str:
        """Rewrite the query for broader recall on a corrective retry pass."""
        cleaned_orig = " ".join(original_query.strip().split())
        cleaned_prev = " ".join(previous_query.strip().split()) or cleaned_orig
        if not cleaned_orig:
            return ""

        messages = [
            {
                "role": "system",
                "content": (
                    "Rewrite the search query to be simpler, clearer, and focused on core keywords "
                    "for better document recall. Output only a single refined query line."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Attempt: {attempt}\n"
                    f"Previous Query: {cleaned_prev}\n"
                    f"Query: {cleaned_orig}"
                ),
            },
        ]

        try:
            raw = self.model_manager.chat(
                messages=messages,
                temperature=0.1,
                max_tokens=120,
            )
            first_line = next(
                (line.strip() for line in raw.splitlines() if line.strip()),
                "",
            )
            refined = _REWRITE_LABEL_RE.sub("", first_line).strip().strip("\"'")
            refined = " ".join(refined.split())
            return refined if refined else cleaned_orig
        except Exception as exc:
            logger.warning(
                "CRAGJudge.refine_query failed; falling back to original query: %s",
                exc,
            )
            return cleaned_orig


__all__ = [
    "ABSTENTION_MESSAGE",
    "CRAGJudge",
]
