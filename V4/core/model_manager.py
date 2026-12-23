"""Thread-safe, memory-aware Foundry Local model lifecycle manager."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from types import TracebackType
from typing import Any, Optional

import numpy as np

from V4.core.config import ModelsConfig
from V4.core.exceptions import EmbeddingError, InferenceError, ModelLoadError
from V4.core.logging_utils import get_logger
from V4.core.schemas import ModelInfo, ModelKind

logger = get_logger(__name__)

_ABSTENTION_TEXT = (
    "Getirilen kaynaklar bu konuyu içermiyor. Bu yüzden soruyu yanıtlayamam."
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "ve",
        "veya",
        "ile",
        "için",
        "icin",
        "bir",
        "bu",
        "şu",
        "su",
        "o",
        "de",
        "da",
        "mi",
        "mı",
        "mu",
        "mü",
        "ne",
        "nedir",
        "nasıl",
        "nasil",
        "ne zaman",
        "kim",
        "nerede",
        "hangi",
        "gibi",
        "kadar",
        "daha",
        "çok",
        "cok",
        "var",
        "yok",
        "olarak",
        "olan",
        "en",
        "ya",
        "hem",
        "ama",
        "fakat",
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "as",
        "at",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "who",
        "which",
        "how",
        "does",
        "do",
    }
)


def _normalize_text(text: str) -> str:
    """Lowercase text while preserving Turkish characters cleanly."""
    return text.replace("İ", "i").lower()


def _tokenize(text: str) -> list[str]:
    """Extract Unicode word tokens preserving Turkish letters."""
    return re.findall(r"\w+", _normalize_text(text), flags=re.UNICODE)


def _content_tokens(text: str) -> set[str]:
    """Return meaningful tokens excluding short noise and common stopwords."""
    return {
        tok
        for tok in _tokenize(text)
        if len(tok) >= 2 and tok not in _STOPWORDS and not tok.isdigit()
    }


def _token_overlap_score(query_tokens: set[str], target_tokens: set[str]) -> float:
    """Compute Turkish-friendly token and 5-char stem overlap ratio in [0, 1]."""
    if not query_tokens or not target_tokens:
        return 0.0
    target_prefixes = {tok[:5] for tok in target_tokens if len(tok) >= 5}
    hits = 0.0
    for qtok in query_tokens:
        if qtok in target_tokens:
            hits += 1.0
        elif len(qtok) >= 5 and qtok[:5] in target_prefixes:
            hits += 0.85
    return min(1.0, hits / len(query_tokens))


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2-normalize a 2D float32 array safely."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, np.float32(1.0))
    return (arr / safe_norms).astype(np.float32, copy=False)


def _deterministic_hash_index(feature: str, dim: int) -> tuple[int, float]:
    """Map a string feature deterministically to an index and sign via blake2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, byteorder="little", signed=False)
    index = raw % dim
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return index, sign


def _mock_embed_single(text: str, dim: int) -> np.ndarray:
    """Generate a deterministic L2-normalized float32 vector via feature hashing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _tokenize(text)

    for tok in tokens:
        idx, sign = _deterministic_hash_index(f"w:{tok}", dim)
        vec[idx] += np.float32(sign * 1.5)
        if len(tok) >= 5:
            stem_idx, stem_sign = _deterministic_hash_index(f"s:{tok[:5]}", dim)
            vec[stem_idx] += np.float32(stem_sign * 0.8)
        if len(tok) >= 3:
            for pos in range(len(tok) - 2):
                gram = tok[pos : pos + 3]
                g_idx, g_sign = _deterministic_hash_index(f"g:{gram}", dim)
                vec[g_idx] += np.float32(g_sign * 0.45)

    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        idx, sign = _deterministic_hash_index(f"fallback:{text}", dim)
        vec[idx] = np.float32(sign)
        return vec
    return (vec / np.float32(norm)).astype(np.float32, copy=False)


def _flatten_messages(messages: list[dict[str, str]]) -> tuple[str, str, str]:
    """Return ``(system_text, user_text, full_text)`` from OpenAI-style messages."""
    system_parts: list[str] = []
    user_parts: list[str] = []
    all_parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content", ""))
        all_parts.append(content)
        if role == "system":
            system_parts.append(content)
        elif role == "user":
            user_parts.append(content)
    return "\n".join(system_parts), "\n".join(user_parts), "\n".join(all_parts)


def _extract_query_and_context(user_text: str) -> tuple[str, str]:
    """Extract question and context blocks from typical RAG prompts."""
    # Support English and Turkish markers cleanly.
    q_match = re.search(
        r"(?:Question|Query|Soru)\s*:\s*(.+?)(?=\n\s*(?:Context|Bağlam|Baglam|Candidates|Adaylar|Answer|Cevap)\s*:|\Z)",
        user_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    c_match = re.search(
        r"(?:Context|Bağlam|Baglam)\s*:\s*(.+?)(?=\n\s*(?:Question|Query|Soru|Answer|Cevap|Instruction|Talimat)\s*:|\Z)",
        user_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    query = q_match.group(1).strip() if q_match else user_text.strip()
    context = c_match.group(1).strip() if c_match else ""
    if not context and not c_match:
        # Handle prompts containing numbered blocks like [1] ... without explicit Context:
        if re.search(r"\[\d+\]|\[Doküman\s+\d+\]", user_text, flags=re.IGNORECASE):
            lines = [
                ln for ln in user_text.splitlines() if ln.strip()
            ]
            context = "\n".join(lines)
    return query, context


def _mock_reranker_response(user_text: str) -> str:
    """Produce valid reranker JSON scoring candidates by query token overlap."""
    query, _ = _extract_query_and_context(user_text)
    query_tokens = _content_tokens(query) or set(_tokenize(query))

    candidates: list[tuple[Any, str]] = []

    # Try JSON array inside the prompt first.
    json_match = re.search(r"\[\s*\{.*?\}\s*\]", user_text, flags=re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed):
                    if isinstance(item, dict):
                        cid = item.get("id", idx)
                        text = str(
                            item.get("text")
                            or item.get("content")
                            or item.get("snippet")
                            or ""
                        )
                        candidates.append((cid, text))
        except json.JSONDecodeError:
            candidates = []

    # Fallback: parse `[id] text` or `id: text` or `1. text` lines.
    if not candidates:
        for idx, raw_line in enumerate(user_text.splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            bracket = re.match(r"^\[([^\]]+)\]\s*(.+)$", line)
            numbered = re.match(r"^(\d+)[.)]\s*(.+)$", line)
            id_line = re.match(
                r"^(?:id|chunk_id)\s*[:=]\s*([^\s|,]+)[,|:\s]+(.+)$",
                line,
                flags=re.IGNORECASE,
            )
            if bracket:
                raw_id = bracket.group(1)
                cid: Any = int(raw_id) if raw_id.isdigit() else raw_id
                candidates.append((cid, bracket.group(2)))
            elif id_line:
                raw_id = id_line.group(1)
                cid = int(raw_id) if raw_id.isdigit() else raw_id
                candidates.append((cid, id_line.group(2)))
            elif numbered:
                candidates.append((int(numbered.group(1)), numbered.group(2)))

    if not candidates:
        candidates = [(0, user_text)]

    scores: list[dict[str, Any]] = []
    for cid, text in candidates:
        target_tokens = _content_tokens(text) or set(_tokenize(text))
        overlap = _token_overlap_score(query_tokens, target_tokens)
        score = round(min(10.0, max(0.0, overlap * 10.0)), 2)
        scores.append({"id": cid, "score": score})

    return json.dumps({"scores": scores}, ensure_ascii=False)


def _mock_crag_response(user_text: str) -> str:
    """Grade query-context relevance as HIGH, AMBIGUOUS, or LOW JSON."""
    query, context = _extract_query_and_context(user_text)
    if not context:
        context = user_text
    q_tokens = _content_tokens(query)
    c_tokens = _content_tokens(context)
    overlap = _token_overlap_score(q_tokens, c_tokens)

    if overlap >= 0.45:
        grade = "HIGH"
        reason = "Retrieved context shares strong lexical overlap with the query."
    elif overlap >= 0.15:
        grade = "AMBIGUOUS"
        reason = "Retrieved context partially matches the query terms."
    else:
        grade = "LOW"
        reason = "Retrieved context lacks sufficient overlap with the query."

    return json.dumps({"grade": grade, "reason": reason}, ensure_ascii=False)


def _mock_evaluator_response(user_text: str, full_lower: str) -> str:
    """Score faithfulness and relevance deterministically."""
    question_match = re.search(
        r"(?:Question|Soru)\s*:\s*(.+?)(?=\n\s*(?:Answer|Cevap|Context|Bağlam)\s*:|\Z)",
        user_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    answer_match = re.search(
        r"(?:Answer|Cevap)\s*:\s*(.+?)(?=\n\s*(?:Context|Bağlam|Question|Soru)\s*:|\Z)",
        user_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    context_match = re.search(
        r"(?:Context|Bağlam|Baglam)\s*:\s*(.+?)(?=\n\s*(?:Question|Soru|Answer|Cevap)\s*:|\Z)",
        user_text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    q_tokens = _content_tokens(question_match.group(1) if question_match else user_text)
    a_tokens = _content_tokens(answer_match.group(1) if answer_match else user_text)
    c_tokens = _content_tokens(context_match.group(1) if context_match else user_text)

    faith_ratio = _token_overlap_score(a_tokens, c_tokens) if context_match else 0.9
    rel_ratio = _token_overlap_score(q_tokens, a_tokens) if question_match else 0.9

    faith_score = max(1, min(5, round(1 + faith_ratio * 4)))
    rel_score = max(1, min(5, round(1 + rel_ratio * 4)))
    explanation = (
        f"Mock judge evaluation based on lexical grounding "
        f"(faithfulness_overlap={faith_ratio:.2f}, relevance_overlap={rel_ratio:.2f})."
    )

    if "json" in full_lower:
        return json.dumps(
            {
                "faithfulness": faith_score,
                "relevance": rel_score,
                "explanation": explanation,
            },
            ensure_ascii=False,
        )
    return (
        f"Faithfulness: {faith_score}/5\n"
        f"Relevance: {rel_score}/5\n"
        f"Explanation: {explanation}"
    )


def _mock_intent_response(user_text: str) -> str:
    """Classify query intent deterministically and return valid JSON."""
    query, _ = _extract_query_and_context(user_text)
    norm = _normalize_text(query)

    if any(
        kw in norm
        for kw in (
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
        )
    ):
        intent = "TABULAR_ANALYSIS"
    elif any(
        kw in norm
        for kw in (
            "hangi belgeler",
            "hangi dosyalar",
            "katalog",
            "listele",
            "yüklü doküman",
            "yuklu dokuman",
            "available documents",
            "list documents",
            "catalog",
        )
    ):
        intent = "CATALOG_QUERY"
    elif any(
        kw in norm
        for kw in (
            "karşılaştır",
            "karsilastir",
            "farklar",
            "özetle tüm",
            "compare",
            "contrast",
            "synthesize",
            "across documents",
            "tüm belgeler",
        )
    ):
        intent = "MULTI_DOC_SYNTHESIS"
    elif re.search(
        r"\b(merhaba|selam|günaydın|iyi günler|teşekkür|sağ ol|nasılsın|hello|hi|hey|thanks|good morning)\b",
        norm,
    ) and len(_content_tokens(query)) <= 3:
        intent = "DIRECT_CHAT"
    else:
        intent = "RAG_QA"

    return json.dumps(
        {
            "intent": intent,
            "confidence": 0.9,
            "reason": f"Rule-based mock intent classification: {intent}.",
        },
        ensure_ascii=False,
    )


def _mock_sql_response(user_text: str) -> str:
    """Generate a safe read-only SELECT statement targeting the referenced table."""
    table_name: Optional[str] = None
    patterns = [
        r"CREATE\s+TABLE\s+[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?",
        r"(?:table_name|table|tablo(?:\s+adı|\s+adi)?)\s*[:=]\s*[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?",
        r"FROM\s+[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?",
    ]
    for pattern in patterns:
        match = re.search(pattern, user_text, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1)
            if candidate.upper() not in {"SELECT", "WHERE", "THE", "A", "SQL"}:
                table_name = candidate
                break

    if not table_name:
        table_name = "data_table"

    return f"SELECT * FROM {table_name} LIMIT 10;"


def _mock_hyde_response(user_text: str) -> str:
    """Generate a short hypothetical passage incorporating query terms."""
    query, _ = _extract_query_and_context(user_text)
    terms = sorted(_content_tokens(query))
    term_str = ", ".join(terms[:8]) if terms else query[:80]
    return (
        f"Bu belge {query} konusunu ele almaktadır. "
        f"İlgili temel kavramlar şunlardır: {term_str}."
    )


def _mock_rewrite_response(user_text: str, full_lower: str) -> str:
    """Generate a rewritten query or newline-separated alternative queries."""
    query, _ = _extract_query_and_context(user_text)
    cleaned = re.sub(r"\s+", " ", query).strip().rstrip("?.!")
    tokens = list(_content_tokens(cleaned))
    keyword_query = " ".join(tokens[:6]) if tokens else cleaned

    is_multi = any(
        kw in full_lower
        for kw in (
            "multi-query",
            "multi query",
            "alternative",
            "alternatif",
            "çoğalt",
            "cogalt",
            "expand",
            "variations",
        )
    )
    if is_multi:
        return f"{cleaned} nedir?\n{keyword_query} detayları"
    return cleaned


def _mock_summary_response(user_text: str) -> str:
    """Generate deterministic summary and tags from provided text."""
    clean = re.sub(r"\s+", " ", user_text).strip()
    snippet = clean[:180].rstrip()
    if len(clean) > 180:
        snippet += "..."
    tokens = []
    for tok in _tokenize(clean):
        if len(tok) >= 4 and tok not in _STOPWORDS and tok not in tokens:
            tokens.append(tok)
        if len(tokens) >= 5:
            break
    tags = ", ".join(tokens) if tokens else "genel, belge"
    return f"Summary: {snippet}\nTags: {tags}"


def _mock_rag_qa_response(user_text: str) -> str:
    """Answer strictly from provided context with [k] citations or abstain."""
    query, context = _extract_query_and_context(user_text)
    if not context.strip():
        return _ABSTENTION_TEXT

    q_tokens = _content_tokens(query)
    if not q_tokens:
        q_tokens = set(_tokenize(query))

    # Split context into indexed source chunks.
    block_pattern = re.compile(
        r"(?:\[(?:Doküman|Document)\s*(\d+)\]|\[(\d+)\])\s*",
        flags=re.IGNORECASE,
    )
    matches = list(block_pattern.finditer(context))
    blocks: list[tuple[int, str]] = []
    if matches:
        for i, match in enumerate(matches):
            idx_str = match.group(1) or match.group(2)
            idx = int(idx_str)
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(context)
            body = context[start:end].strip()
            if body:
                blocks.append((idx, body))
    else:
        blocks.append((1, context.strip()))

    scored_sentences: list[tuple[float, int, str]] = []
    for idx, body in blocks:
        # Remove optional source header prefix like "(Kaynak: file.txt)"
        body_clean = re.sub(r"^\([^)]*\)\s*", "", body).strip()
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+|\n+", body_clean)
            if s.strip()
        ]
        for sentence in sentences:
            s_tokens = _content_tokens(sentence)
            overlap = _token_overlap_score(q_tokens, s_tokens)
            if overlap > 0.0:
                scored_sentences.append((overlap, idx, sentence))

    if not scored_sentences:
        return _ABSTENTION_TEXT

    scored_sentences.sort(key=lambda item: item[0], reverse=True)
    best_overlap = scored_sentences[0][0]
    if best_overlap < 0.2:
        return _ABSTENTION_TEXT

    selected: list[tuple[int, str]] = []
    seen_texts: set[str] = set()
    for overlap, idx, sentence in scored_sentences:
        if overlap < max(0.2, best_overlap * 0.6):
            continue
        if sentence in seen_texts:
            continue
        seen_texts.add(sentence)
        selected.append((idx, sentence))
        if len(selected) >= 2:
            break

    parts = [f"{sentence} [{idx}]" for idx, sentence in selected]
    return " ".join(parts)


def _default_mock_llm(messages: list[dict[str, str]]) -> str:
    """Dispatch smart rule-based mock LLM responses based on prompt cues."""
    system_text, user_text, full_text = _flatten_messages(messages)
    full_lower = _normalize_text(full_text)
    sys_lower = _normalize_text(system_text)
    effective_user = user_text or full_text

    # 1. Reranker JSON
    if any(kw in full_lower for kw in ("rerank", "yeniden sırala", "yeniden sirala")) or (
        "json" in full_lower and "scores" in full_lower
    ):
        return _mock_reranker_response(effective_user)

    # 2. CRAG Judge JSON
    if any(
        kw in full_lower
        for kw in (
            "crag",
            "grade the relevance",
            "alaka değerlendirme",
            "alaka degerlendirme",
            "ambiguous",
        )
    ):
        return _mock_crag_response(effective_user)

    # 3. Evaluator Judge
    if "faithfulness" in full_lower or "sadakat" in full_lower:
        return _mock_evaluator_response(effective_user, full_lower)

    # 4. Intent Router JSON
    if any(
        kw in full_lower
        for kw in (
            "intent",
            "niyet sınıflandırma",
            "niyet siniflandirma",
            "direct_chat",
            "tabular_analysis",
            "catalog_query",
        )
    ):
        return _mock_intent_response(effective_user)

    # 5. Tabular SQL
    if any(
        kw in full_lower
        for kw in (
            "generate sql",
            "sqlite query",
            "sql sorgusu",
            "sql üret",
            "sql uret",
            "create table",
            "select statement",
        )
    ) or ("sql" in sys_lower and "table" in full_lower):
        return _mock_sql_response(effective_user)

    # 6. HyDE
    if any(
        kw in full_lower
        for kw in ("hyde", "hypothetical document", "varsayımsal belge", "varsayimsal belge")
    ):
        return _mock_hyde_response(effective_user)

    # 7. Query Rewrite / Multi-Query
    if any(
        kw in full_lower
        for kw in (
            "rewrite",
            "yeniden yaz",
            "multi-query",
            "multi query",
            "alternative queries",
            "alternatif sorgu",
            "sorgu çoğalt",
            "sorgu cogalt",
            "expand query",
        )
    ):
        return _mock_rewrite_response(effective_user, full_lower)

    # 8. Summary / Tags
    if any(
        kw in full_lower
        for kw in ("summary:", "tags:", "özet ve etiket", "ozet ve etiket", "summarize and tag")
    ):
        return _mock_summary_response(effective_user)

    # 9. Cited RAG QA
    if (
        re.search(r"(?:Context|Bağlam|Baglam)\s*:", effective_user, flags=re.IGNORECASE)
        or re.search(r"\[(?:Doküman\s*)?\d+\]", effective_user, flags=re.IGNORECASE)
    ):
        return _mock_rag_qa_response(effective_user)

    # 10. General chat fallback
    stripped = effective_user.strip()
    if not stripped:
        return "Merhaba, size nasıl yardımcı olabilirim?"
    return f"Mock yanıt: {stripped[:200]}"


class FoundryModelManager:
    """Thread-safe, memory-aware lifecycle manager for Foundry Local models.

    Supports lazy loading, single-model low-memory mutual exclusion, idle TTL
    unloading, deterministic offline ``mock=True`` mode, and lazy SDK imports
    so ``foundry_local_sdk`` and ``openai`` are never imported in mock mode.
    """

    def __init__(
        self,
        config: Optional[ModelsConfig] = None,
        mock: Optional[bool] = None,
    ) -> None:
        self.config: ModelsConfig = config.model_copy(deep=True) if config else ModelsConfig()
        self.mock: bool = self.config.mock_mode if mock is None else bool(mock)
        self._lock: threading.RLock = threading.RLock()

        self._loaded: dict[ModelKind, bool] = {
            ModelKind.LLM: False,
            ModelKind.EMBEDDING: False,
        }
        self._last_used_mono: dict[ModelKind, Optional[float]] = {
            ModelKind.LLM: None,
            ModelKind.EMBEDDING: None,
        }
        self._last_used_dt: dict[ModelKind, Optional[datetime]] = {
            ModelKind.LLM: None,
            ModelKind.EMBEDDING: None,
        }
        self._model_ids: dict[ModelKind, str] = {
            ModelKind.LLM: (
                f"mock-{self.config.llm_alias}" if self.mock else self.config.llm_alias
            ),
            ModelKind.EMBEDDING: (
                f"mock-{self.config.embedding_alias}"
                if self.mock
                else self.config.embedding_alias
            ),
        }

        self._mock_responder: Optional[Callable[[list[dict[str, str]]], str]] = None

        # Real SDK handles — populated lazily only when mock=False.
        self._sdk_manager: Any = None
        self._sdk_models: dict[ModelKind, Any] = {}
        self._embedding_client: Any = None
        self._openai_client: Any = None
        self._web_service_started: bool = False

    def __enter__(self) -> FoundryModelManager:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> bool:
        self.unload_all()
        return False

    def set_mock_responder(
        self,
        responder: Optional[Callable[[list[dict[str, str]]], str]],
    ) -> None:
        """Register or clear a custom mock LLM responder callback."""
        with self._lock:
            self._mock_responder = responder

    def is_loaded(self, kind: ModelKind) -> bool:
        """Return whether the specified model kind is currently loaded."""
        with self._lock:
            return self._loaded[kind]

    def unload(self, kind: ModelKind) -> bool:
        """Unload a specific model kind if currently loaded.

        Returns:
            ``True`` if the model was loaded and has been unloaded, else ``False``.
        """
        with self._lock:
            return self._unload_locked(kind)

    def _unload_locked(self, kind: ModelKind) -> bool:
        if not self._loaded[kind]:
            return False

        if not self.mock:
            model_obj = self._sdk_models.pop(kind, None)
            if model_obj is not None:
                try:
                    model_obj.unload()
                except Exception as exc:
                    logger.warning(
                        "Error while unloading %s model: %s", kind.value, exc
                    )
            if kind == ModelKind.EMBEDDING:
                self._embedding_client = None
            elif kind == ModelKind.LLM:
                self._openai_client = None
                if self._web_service_started and self._sdk_manager is not None:
                    try:
                        self._sdk_manager.stop_web_service()
                    except Exception as exc:
                        logger.warning("Error stopping web service: %s", exc)
                    finally:
                        self._web_service_started = False

        self._loaded[kind] = False
        logger.debug("Unloaded model kind=%s (mock=%s)", kind.value, self.mock)
        return True

    def unload_all(self) -> None:
        """Unload all currently loaded models."""
        with self._lock:
            for kind in (ModelKind.LLM, ModelKind.EMBEDDING):
                self._unload_locked(kind)

    def unload_idle_models(self, now: Optional[float] = None) -> list[ModelKind]:
        """Unload models whose idle time meets or exceeds ``idle_unload_seconds``.

        Args:
            now: Optional monotonic timestamp override for deterministic tests.

        Returns:
            List of model kinds that were unloaded.
        """
        ttl = self.config.idle_unload_seconds
        if ttl <= 0:
            return []

        current = time.monotonic() if now is None else float(now)
        unloaded: list[ModelKind] = []
        with self._lock:
            for kind in (ModelKind.LLM, ModelKind.EMBEDDING):
                if not self._loaded[kind]:
                    continue
                last_used = self._last_used_mono[kind]
                if last_used is not None and (current - last_used) >= ttl:
                    if self._unload_locked(kind):
                        unloaded.append(kind)
        return unloaded

    def get_model_status(self) -> dict[ModelKind, ModelInfo]:
        """Return runtime status snapshots for both LLM and embedding models."""
        now_mono = time.monotonic()
        with self._lock:
            status: dict[ModelKind, ModelInfo] = {}
            for kind in (ModelKind.LLM, ModelKind.EMBEDDING):
                alias = (
                    self.config.llm_alias
                    if kind == ModelKind.LLM
                    else self.config.embedding_alias
                )
                last_mono = self._last_used_mono[kind]
                idle_secs = (
                    round(max(0.0, now_mono - last_mono), 3)
                    if last_mono is not None and self._loaded[kind]
                    else None
                )
                status[kind] = ModelInfo(
                    alias=alias,
                    model_id=self._model_ids[kind],
                    kind=kind,
                    loaded=self._loaded[kind],
                    mock=self.mock,
                    last_used_at=self._last_used_dt[kind],
                    idle_seconds=idle_secs,
                    embedding_dim=(
                        self.config.embedding_dim
                        if kind == ModelKind.EMBEDDING
                        else None
                    ),
                )
            return status

    def _touch_locked(self, kind: ModelKind) -> None:
        self._last_used_mono[kind] = time.monotonic()
        self._last_used_dt[kind] = datetime.now(timezone.utc)

    def _ensure_sdk_manager_locked(self) -> Any:
        """Lazily import and initialize FoundryLocalManager (mock=False only)."""
        if self._sdk_manager is not None:
            return self._sdk_manager

        try:
            from foundry_local_sdk import (  # type: ignore[import-not-found]
                Configuration,
                FoundryLocalManager,
            )

            web_config = Configuration.WebService(urls=self.config.web_service_url)
            sdk_config = Configuration(app_name=self.config.app_name, web=web_config)
            try:
                FoundryLocalManager.initialize(sdk_config)
            except Exception:
                # Singleton may already be initialized in the current process.
                logger.debug("FoundryLocalManager singleton already initialized.")
            self._sdk_manager = FoundryLocalManager.instance
            return self._sdk_manager
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to initialize Foundry Local SDK: {exc}",
                details={"app_name": self.config.app_name},
            ) from exc

    def _ensure_loaded_locked(self, kind: ModelKind) -> None:
        """Ensure the requested model kind is loaded, enforcing low-memory policy."""
        if self.config.low_memory_mode:
            other = (
                ModelKind.EMBEDDING if kind == ModelKind.LLM else ModelKind.LLM
            )
            if self._loaded[other]:
                logger.debug(
                    "low_memory_mode active: unloading %s before loading %s",
                    other.value,
                    kind.value,
                )
                self._unload_locked(other)

        if self._loaded[kind]:
            return

        if self.mock:
            self._loaded[kind] = True
            self._touch_locked(kind)
            logger.debug("Loaded mock model kind=%s", kind.value)
            return

        # Real Foundry Local SDK path (lazy imports only).
        alias = (
            self.config.llm_alias
            if kind == ModelKind.LLM
            else self.config.embedding_alias
        )
        try:
            manager = self._ensure_sdk_manager_locked()
            model_obj = manager.catalog.get_model(alias)
            if not model_obj.is_cached:
                logger.info("Downloading model alias=%s ...", alias)
                model_obj.download()
            logger.info("Loading model alias=%s ...", alias)
            model_obj.load()
            self._sdk_models[kind] = model_obj
            self._model_ids[kind] = getattr(model_obj, "id", alias)

            if kind == ModelKind.EMBEDDING:
                self._embedding_client = model_obj.get_embedding_client()
            else:
                import openai  # type: ignore[import-not-found]

                if not self._web_service_started:
                    manager.start_web_service()
                    self._web_service_started = True
                endpoint = manager.urls[0]
                base_url = (
                    endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1"
                )
                self._openai_client = openai.OpenAI(
                    base_url=base_url,
                    api_key="not-needed",
                )

            self._loaded[kind] = True
            self._touch_locked(kind)
        except ModelLoadError:
            raise
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load model '{alias}' ({kind.value}): {exc}",
                details={"alias": alias, "kind": kind.value},
            ) from exc

    def embed(self, texts: list[str]) -> np.ndarray:
        """Generate L2-normalized ``float32`` embeddings for a batch of texts.

        Args:
            texts: Sequence of non-empty strings to embed.

        Returns:
            2D ``np.ndarray`` of shape ``(len(texts), embedding_dim)`` and dtype
            ``np.float32`` with unit L2 norm rows.

        Raises:
            EmbeddingError: If any input string is empty/whitespace or SDK fails.
        """
        dim = self.config.embedding_dim
        if len(texts) == 0:
            return np.empty((0, dim), dtype=np.float32)

        for idx, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise EmbeddingError(
                    f"Cannot embed empty or whitespace-only text at index {idx}.",
                    details={"index": idx},
                )

        with self._lock:
            self.unload_idle_models()
            self._ensure_loaded_locked(ModelKind.EMBEDDING)
            try:
                if self.mock:
                    rows = [_mock_embed_single(text, dim) for text in texts]
                    matrix = np.vstack(rows).astype(np.float32, copy=False)
                else:
                    raw_vectors: list[list[float]] = []
                    for text in texts:
                        response = self._embedding_client.generate_embedding(text)
                        raw_vectors.append(response.data[0].embedding)
                    matrix = _l2_normalize_matrix(
                        np.asarray(raw_vectors, dtype=np.float32)
                    )
                    if matrix.shape != (len(texts), dim):
                        raise EmbeddingError(
                            f"Unexpected embedding matrix shape {matrix.shape}; "
                            f"expected {(len(texts), dim)}.",
                            details={
                                "actual_shape": list(matrix.shape),
                                "expected_shape": [len(texts), dim],
                            },
                        )
                self._touch_locked(ModelKind.EMBEDDING)
                return matrix
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError(
                    f"Embedding generation failed: {exc}",
                    details={"batch_size": len(texts), "mock": self.mock},
                ) from exc

    def embed_one(self, text: str) -> np.ndarray:
        """Generate a single 1D L2-normalized ``float32`` embedding vector."""
        return self.embed([text])[0]

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> str:
        """Generate a complete chat response for OpenAI-style messages."""
        temp = self.config.llm_temperature if temperature is None else temperature
        tokens = self.config.llm_max_tokens if max_tokens is None else max_tokens

        with self._lock:
            self.unload_idle_models()
            self._ensure_loaded_locked(ModelKind.LLM)
            try:
                if self.mock:
                    responder = self._mock_responder or _default_mock_llm
                    output = responder(messages)
                    self._touch_locked(ModelKind.LLM)
                    return str(output)

                kwargs: dict[str, Any] = {
                    "model": self._model_ids[ModelKind.LLM],
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": tokens,
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                response = self._openai_client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                self._touch_locked(ModelKind.LLM)
                return content
            except InferenceError:
                raise
            except Exception as exc:
                raise InferenceError(
                    f"LLM inference failed: {exc}",
                    details={"model_id": self._model_ids[ModelKind.LLM], "mock": self.mock},
                ) from exc

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Yield response text chunks for streaming chat generation."""
        if self.mock:
            full_text = self.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            tokens = re.findall(r"\S+\s*", full_text)
            if not tokens and full_text:
                tokens = [full_text]
            for chunk in tokens:
                yield chunk
            return

        temp = self.config.llm_temperature if temperature is None else temperature
        tokens_limit = self.config.llm_max_tokens if max_tokens is None else max_tokens

        with self._lock:
            self.unload_idle_models()
            self._ensure_loaded_locked(ModelKind.LLM)
            try:
                stream = self._openai_client.chat.completions.create(
                    model=self._model_ids[ModelKind.LLM],
                    messages=messages,
                    temperature=temp,
                    max_tokens=tokens_limit,
                    stream=True,
                )
            except Exception as exc:
                raise InferenceError(
                    f"Failed to start streaming LLM inference: {exc}",
                    details={"model_id": self._model_ids[ModelKind.LLM]},
                ) from exc

            try:
                for event in stream:
                    delta = event.choices[0].delta.content if event.choices else None
                    if delta:
                        yield delta
                self._touch_locked(ModelKind.LLM)
            except Exception as exc:
                raise InferenceError(
                    f"Streaming LLM inference interrupted: {exc}",
                    details={"model_id": self._model_ids[ModelKind.LLM]},
                ) from exc


__all__ = ["FoundryModelManager"]
