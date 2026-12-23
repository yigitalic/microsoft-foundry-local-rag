"""5-way intent router combining fast deterministic rules and LLM JSON classification."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import IntentType

logger = get_logger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)

_GREETING_RE = re.compile(
    r"\b(merhaba|selam|günaydın|gunaydin|iyi günler|iyi gunler|teşekkür|tesekkur|"
    r"teşekkürler|tesekkurler|sağ ol|sag ol|nasılsın|nasilsin|hoşça kal|görüşürüz|"
    r"hello|hi|hey|thanks|thank you|good morning|good evening)\b",
    flags=re.IGNORECASE,
)

_TABULAR_KEYWORDS: tuple[str, ...] = (
    "ortalama",
    "toplam",
    "sayısı",
    "sayisi",
    "maksimum",
    "minimum",
    "csv",
    "excel",
    "xlsx",
    "tablo",
    "satır",
    "satir",
    "sütun",
    "sutun",
    "sum",
    "average",
    "count",
    "sql",
    "group by",
    "kaç görev",
    "kac gorev",
    "kaç satır",
    "kac satir",
)

_CATALOG_KEYWORDS: tuple[str, ...] = (
    "hangi belgeler",
    "hangi dosyalar",
    "hangi dokümanlar",
    "hangi dokumanlar",
    "katalog",
    "listele",
    "yüklü doküman",
    "yuklu dokuman",
    "yüklü belge",
    "yuklu belge",
    "available documents",
    "list documents",
    "catalog",
)

_SYNTHESIS_KEYWORDS: tuple[str, ...] = (
    "karşılaştır",
    "karsilastir",
    "farklar",
    "farkları",
    "farklari",
    "özetle tüm",
    "ozetle tum",
    "tüm belgeler",
    "tum belgeler",
    "tüm dokümanlar",
    "tum dokumanlar",
    "sentezle",
    "compare",
    "contrast",
    "synthesize",
    "across documents",
)


def _normalize(text: str) -> str:
    """Lowercase text safely preserving Turkish 'İ' -> 'i'."""
    return text.replace("İ", "i").lower().strip()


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


def _rule_based_classify(query: str) -> tuple[IntentType, str]:
    """Deterministic fallback intent classifier."""
    norm = _normalize(query)
    if not norm:
        return IntentType.DIRECT_CHAT, "Empty query routed to direct chat."

    if any(kw in norm for kw in _TABULAR_KEYWORDS):
        return IntentType.TABULAR_ANALYSIS, "Rule fallback matched tabular analytics keywords."
    if any(kw in norm for kw in _CATALOG_KEYWORDS):
        return IntentType.CATALOG_QUERY, "Rule fallback matched document catalog keywords."
    if any(kw in norm for kw in _SYNTHESIS_KEYWORDS):
        return IntentType.MULTI_DOC_SYNTHESIS, "Rule fallback matched multi-document synthesis keywords."

    words = re.findall(r"\w+", norm, flags=re.UNICODE)
    if _GREETING_RE.search(norm) and len(words) <= 5:
        return IntentType.DIRECT_CHAT, "Rule fallback matched short greeting or small talk."

    return IntentType.RAG_QA, "Default knowledge base QA intent."


class IntentRouter:
    """Route inbound user queries into one of 5 V4 agentic execution intents."""

    def __init__(self, model_manager: FoundryModelManager) -> None:
        self.model_manager: FoundryModelManager = model_manager

    def classify(
        self,
        query: str,
        has_tabular_datasets: bool = False,
    ) -> tuple[IntentType, str]:
        """Classify ``query`` into ``(IntentType, reason)`` with safe fallback."""
        cleaned = " ".join(query.strip().split())
        if not cleaned:
            return IntentType.DIRECT_CHAT, "Empty query routed to direct chat."

        norm = _normalize(cleaned)
        words = re.findall(r"\w+", norm, flags=re.UNICODE)
        if _GREETING_RE.search(norm) and len(words) <= 3:
            return IntentType.DIRECT_CHAT, "Fast-path greeting detected."

        tabular_note = (
            "Tabular datasets are available in this collection."
            if has_tabular_datasets
            else "No tabular datasets are currently registered."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Classify the user query intent into exactly one of: "
                    "DIRECT_CHAT, RAG_QA, TABULAR_ANALYSIS, MULTI_DOC_SYNTHESIS, CATALOG_QUERY. "
                    f"{tabular_note} "
                    'Respond strictly as JSON: {"intent": "<INTENT>", "confidence": 0.9, "reason": "<short reason>"}'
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
                max_tokens=160,
                response_format={"type": "json_object"},
            )
            parsed = _extract_json_dict(raw)
            if parsed is not None:
                raw_intent = str(parsed.get("intent", "")).strip().upper()
                reason = str(parsed.get("reason", "")).strip() or f"LLM classified as {raw_intent}."
                try:
                    return IntentType(raw_intent), reason
                except ValueError:
                    logger.warning(
                        "IntentRouter received unknown intent '%s'; using rule fallback.",
                        raw_intent,
                    )
            else:
                logger.warning(
                    "IntentRouter failed to parse JSON response; using rule fallback."
                )
        except Exception as exc:
            logger.warning(
                "IntentRouter LLM call failed; using rule fallback: %s",
                exc,
            )

        return _rule_based_classify(cleaned)


__all__ = ["IntentRouter"]
