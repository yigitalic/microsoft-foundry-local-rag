"""Single-call JSON Batch LLM Reranker with graceful RRF fallback."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import RetrievedChunk

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Safely extract and parse the first JSON object from an LLM response."""
    if not raw_text or not raw_text.strip():
        return None

    text = raw_text.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            parsed = json.loads(snippet)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None

    return None


class BatchLLMReranker:
    """Rerank all retrieved candidates in a single structured JSON LLM call."""

    def __init__(
        self,
        model_manager: FoundryModelManager,
        max_snippet_chars: int = 500,
    ) -> None:
        self.model_manager: FoundryModelManager = model_manager
        self.max_snippet_chars: int = max(80, int(max_snippet_chars))

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score and rerank ``candidates`` in a single LLM call, returning top ``top_k``.

        Falls back safely to the original RRF ordering if the LLM fails or returns
        malformed JSON.
        """
        if not candidates or top_k <= 0:
            return []

        payload_items: list[dict[str, str]] = []
        for rc in candidates:
            raw_text = str(rc.chunk.metadata.get("raw_content") or rc.chunk.content)
            snippet = " ".join(raw_text.split())[: self.max_snippet_chars]
            payload_items.append({"id": rc.chunk.id, "text": snippet})

        candidates_json = json.dumps(payload_items, ensure_ascii=False)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precision passage reranker. Rerank all candidate passages "
                    "for relevance to the query on a 0-10 scale. "
                    'Respond ONLY with valid JSON: {"scores": [{"id": "<chunk_id>", "score": <float>}]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Query: {query}\n\n"
                    f"Candidates:\n{candidates_json}"
                ),
            },
        ]

        try:
            raw_response = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            logger.warning(
                "BatchLLMReranker LLM call failed; falling back to RRF order: %s",
                exc,
            )
            return list(candidates[:top_k])

        parsed = _extract_json_object(raw_response)
        if parsed is None or not isinstance(parsed.get("scores"), list):
            logger.warning(
                "BatchLLMReranker received invalid JSON; falling back to RRF order."
            )
            return list(candidates[:top_k])

        score_map: dict[str, float] = {}
        for entry in parsed["scores"]:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("id")
            raw_score = entry.get("score")
            if cid is None or raw_score is None:
                continue
            try:
                numeric = float(raw_score)
            except (TypeError, ValueError):
                continue
            clamped = max(0.0, min(10.0, numeric))
            score_map[str(cid)] = round(clamped, 4)

        if not score_map:
            logger.warning(
                "BatchLLMReranker parsed zero valid scores; falling back to RRF order."
            )
            return list(candidates[:top_k])

        reranked: list[RetrievedChunk] = []
        for rc in candidates:
            r_score = score_map.get(rc.chunk.id, 0.0)
            reranked.append(
                rc.model_copy(
                    update={
                        "rerank_score": r_score,
                        "final_score": r_score,
                    }
                )
            )

        reranked.sort(
            key=lambda item: (
                item.rerank_score if item.rerank_score is not None else -1.0,
                item.rrf_score,
            ),
            reverse=True,
        )
        return reranked[:top_k]


__all__ = ["BatchLLMReranker"]
