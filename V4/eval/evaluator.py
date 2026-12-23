"""Offline and live-model RAG evaluation and benchmarking suite for V4.0."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional, Union

from V4.agents.orchestrator import RAGOrchestrator
from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import (
    EvalCase,
    EvalCaseResult,
    EvalRunSummary,
    QueryRequest,
    QueryResponse,
)

logger = get_logger(__name__)

_FAITHFULNESS_TEXT_RE = re.compile(
    r"Faithfulness\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:/\s*5)?",
    flags=re.IGNORECASE,
)
_RELEVANCE_TEXT_RE = re.compile(
    r"Relevance\s*[:=]\s*(\d+(?:\.\d+)?)\s*(?:/\s*5)?",
    flags=re.IGNORECASE,
)
_EXPLANATION_TEXT_RE = re.compile(
    r"Explanation\s*[:=]\s*(.+)",
    flags=re.IGNORECASE | re.DOTALL,
)


def _normalize_tr(text: str) -> str:
    """Normalize text to lowercase with Turkish dotted-I handling."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def _normalize_ascii_friendly(text: str) -> str:
    """Normalize text for case-insensitive matching preserving Turkish chars."""
    return text.replace("İ", "i").lower()


def _clamp_score(value: float, low: float = 0.0, high: float = 5.0) -> float:
    """Clamp a numeric judge score to ``[low, high]``."""
    return round(max(low, min(high, float(value))), 3)


def build_default_eval_cases(collection_id: str = "default") -> list[EvalCase]:
    """Return the standard 5-case benchmark aligned with ``documents/``.

    Covers factual QA, technical QA, tabular/schedule analysis, and
    out-of-domain abstention verification.
    """
    return [
        EvalCase(
            id="eval_factual_report_deadline",
            category="factual_qa",
            question="Final staj raporunun son teslim tarihi ve saati nedir?",
            expected_answer_keywords=["24 Temmuz", "17:00"],
            expected_sources=["staj_rehberi.txt"],
            expect_abstention=False,
            collection_id=collection_id,
        ),
        EvalCase(
            id="eval_factual_mentor_meeting",
            category="factual_qa",
            question="Mentor Barbaros Bey ile haftalık toplantı hangi gün ve saatte yapılır?",
            expected_answer_keywords=["Barbaros", "Cuma", "16:00"],
            expected_sources=["staj_rehberi.txt"],
            expect_abstention=False,
            collection_id=collection_id,
        ),
        EvalCase(
            id="eval_technical_hardware",
            category="technical_qa",
            question="Microsoft Foundry Local hangi donanım hızlandırıcılarını destekler?",
            expected_answer_keywords=["CPU", "GPU", "NPU"],
            expected_sources=["foundry_local_info.txt"],
            expect_abstention=False,
            collection_id=collection_id,
        ),
        EvalCase(
            id="eval_tabular_schedule",
            category="tabular_qa",
            question="staj_takvimi.csv tablosundaki toplam satır ve görevleri listele.",
            expected_answer_keywords=["Ahmet Yilmaz", "Tamamlandi"],
            expected_sources=["staj_takvimi.csv"],
            expect_abstention=False,
            collection_id=collection_id,
        ),
        EvalCase(
            id="eval_out_of_domain_abstention",
            category="abstention",
            question="Mars kolonisinde stajyerlere uzay mekiği servisi sağlanıyor mu?",
            expected_answer_keywords=[],
            expected_sources=[],
            expect_abstention=True,
            collection_id=collection_id,
        ),
    ]


class RAGEvaluator:
    """Automated RAG benchmark runner with deterministic and LLM-as-a-Judge metrics."""

    def __init__(
        self,
        orchestrator: RAGOrchestrator,
        model_manager: FoundryModelManager,
    ) -> None:
        self.orchestrator: RAGOrchestrator = orchestrator
        self.model_manager: FoundryModelManager = model_manager

    def _collect_retrieved_sources(
        self,
        response: QueryResponse,
        collection_id: str,
    ) -> list[str]:
        """Extract unique source filenames from citations, chunks, and executed SQL."""
        sources: list[str] = []
        seen: set[str] = set()

        def _add(name: Optional[str]) -> None:
            if not name:
                return
            cleaned = str(name).strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                sources.append(cleaned)

        for cit in response.citations:
            _add(cit.source_file)
        for item in response.retrieved_chunks:
            _add(item.chunk.source_file)

        if response.sql_executed:
            sql_lower = response.sql_executed.lower()
            try:
                tables = self.orchestrator.db.list_tabular_datasets(
                    collection_id=collection_id
                )
                for tbl in tables:
                    if tbl.table_name.lower() in sql_lower:
                        _add(tbl.source_file)
            except Exception as exc:
                logger.warning(
                    "Failed to resolve tabular source file from SQL: %s", exc
                )

        return sources

    @staticmethod
    def _compute_source_recall(
        expected_sources: list[str],
        retrieved_sources: list[str],
        abstention_correct: bool,
    ) -> float:
        """Compute fraction of expected source files present in retrieved sources."""
        if not expected_sources:
            return 1.0 if abstention_correct else 0.0

        retrieved_norm = {
            _normalize_ascii_friendly(Path(src).name) for src in retrieved_sources
        } | {_normalize_ascii_friendly(src) for src in retrieved_sources}

        hits = 0
        for expected in expected_sources:
            exp_full = _normalize_ascii_friendly(expected)
            exp_base = _normalize_ascii_friendly(Path(expected).name)
            if exp_full in retrieved_norm or exp_base in retrieved_norm:
                hits += 1
        return round(hits / len(expected_sources), 4)

    @staticmethod
    def _compute_keyword_hit_rate(
        expected_keywords: list[str],
        answer: str,
        abstention_correct: bool,
    ) -> float:
        """Compute Turkish-aware case-insensitive keyword hit rate in ``answer``."""
        if not expected_keywords:
            return 1.0 if abstention_correct else 0.0

        ans_norm = _normalize_ascii_friendly(answer)
        ans_tr = _normalize_tr(answer)

        hits = 0
        for kw in expected_keywords:
            kw_norm = _normalize_ascii_friendly(kw)
            kw_tr = _normalize_tr(kw)
            if kw_norm in ans_norm or kw_tr in ans_tr:
                hits += 1
        return round(hits / len(expected_keywords), 4)

    @staticmethod
    def _build_judge_context(response: QueryResponse) -> str:
        """Construct a concise context string for LLM-as-a-Judge grounding checks."""
        parts: list[str] = []
        for idx, item in enumerate(response.retrieved_chunks[:5], start=1):
            snippet = item.chunk.content.strip()[:600]
            parts.append(f"[{idx}] ({item.chunk.source_file}) {snippet}")

        if response.tabular_result:
            preview_rows = response.tabular_result[:10]
            parts.append(
                "Tabular Result: "
                + json.dumps(preview_rows, ensure_ascii=False, default=str)[:1500]
            )

        if not parts and response.citations:
            for cit in response.citations:
                parts.append(f"[{cit.index}] ({cit.source_file}) {cit.snippet}")

        return "\n".join(parts) if parts else "(No context retrieved)"

    @staticmethod
    def _parse_judge_output(
        raw_output: str,
        fallback_faithfulness: float,
        fallback_relevance: float,
    ) -> tuple[float, float, str]:
        """Parse JSON or structured text judge output with deterministic fallback."""
        cleaned = raw_output.strip()

        # 1. Try JSON object extraction (supports fenced code blocks too).
        json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if json_match:
            try:
                payload = json.loads(json_match.group(0))
                if isinstance(payload, dict):
                    faith = payload.get("faithfulness")
                    rel = payload.get("relevance")
                    expl = str(payload.get("explanation") or "").strip()
                    if faith is not None and rel is not None:
                        return (
                            _clamp_score(float(faith)),
                            _clamp_score(float(rel)),
                            expl or "Parsed JSON judge score.",
                        )
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

        # 2. Try regex extraction for `Faithfulness: X/5` / `Relevance: Y/5`.
        f_match = _FAITHFULNESS_TEXT_RE.search(cleaned)
        r_match = _RELEVANCE_TEXT_RE.search(cleaned)
        if f_match and r_match:
            e_match = _EXPLANATION_TEXT_RE.search(cleaned)
            expl = (
                e_match.group(1).strip().splitlines()[0]
                if e_match
                else "Parsed text judge score."
            )
            return (
                _clamp_score(float(f_match.group(1))),
                _clamp_score(float(r_match.group(1))),
                expl,
            )

        # 3. Deterministic fallback.
        return (
            _clamp_score(fallback_faithfulness),
            _clamp_score(fallback_relevance),
            "Deterministic fallback score (judge output could not be parsed).",
        )

    def _score_with_judge(
        self,
        case: EvalCase,
        response: QueryResponse,
        source_recall: float,
        keyword_hit_rate: float,
    ) -> tuple[float, float, str]:
        """Score faithfulness and relevance in [0, 5] using LLM-as-a-Judge."""
        if case.expect_abstention and response.abstained:
            return (
                5.0,
                5.0,
                "Out-of-domain query correctly abstained.",
            )

        fallback_faith = 1.0 + 4.0 * source_recall
        fallback_rel = 1.0 + 4.0 * keyword_hit_rate

        context_text = self._build_judge_context(response)
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an objective RAG evaluation judge. "
                    "Evaluate the Answer for faithfulness to the Context and relevance to the Question "
                    "on a 0 to 5 scale. Respond strictly in JSON with keys: "
                    '"faithfulness" (0-5), "relevance" (0-5), and "explanation" (short string).'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question: {case.question}\n"
                    f"Context: {context_text}\n"
                    f"Answer: {response.answer}"
                ),
            },
        ]

        try:
            raw_output = self.model_manager.chat(
                messages=messages,
                temperature=0.0,
                max_tokens=256,
            )
            return self._parse_judge_output(
                raw_output=raw_output,
                fallback_faithfulness=fallback_faith,
                fallback_relevance=fallback_rel,
            )
        except Exception as exc:
            logger.warning(
                "LLM judge failed for case '%s'; using deterministic fallback: %s",
                case.id,
                exc,
            )
            return (
                _clamp_score(fallback_faith),
                _clamp_score(fallback_rel),
                f"Deterministic fallback score due to judge error: {exc}",
            )

    def evaluate_case(self, case: EvalCase) -> EvalCaseResult:
        """Run a single evaluation case end-to-end and return detailed metrics."""
        t0 = time.perf_counter()
        request = QueryRequest(
            query=case.question,
            collection_id=case.collection_id,
            use_cache=False,
        )
        response = self.orchestrator.query(request)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        retrieved_sources = self._collect_retrieved_sources(
            response=response,
            collection_id=case.collection_id,
        )
        abstention_correct = bool(response.abstained == case.expect_abstention)
        source_recall = self._compute_source_recall(
            expected_sources=case.expected_sources,
            retrieved_sources=retrieved_sources,
            abstention_correct=abstention_correct,
        )
        keyword_hit_rate = self._compute_keyword_hit_rate(
            expected_keywords=case.expected_answer_keywords,
            answer=response.answer,
            abstention_correct=abstention_correct,
        )
        faithfulness, relevance, explanation = self._score_with_judge(
            case=case,
            response=response,
            source_recall=source_recall,
            keyword_hit_rate=keyword_hit_rate,
        )

        return EvalCaseResult(
            case_id=case.id,
            category=case.category,
            question=case.question,
            answer=response.answer,
            retrieved_sources=retrieved_sources,
            citation_count=len(response.citations),
            abstained=response.abstained,
            source_recall=source_recall,
            keyword_hit_rate=keyword_hit_rate,
            faithfulness=faithfulness,
            relevance=relevance,
            abstention_correct=abstention_correct,
            latency_ms=latency_ms,
            explanation=explanation,
        )

    def run(
        self,
        cases: Optional[list[EvalCase]] = None,
        collection_id: str = "default",
    ) -> EvalRunSummary:
        """Execute a full benchmark suite and return aggregate metrics."""
        eval_cases = (
            list(cases)
            if cases is not None
            else build_default_eval_cases(collection_id=collection_id)
        )
        results: list[EvalCaseResult] = [
            self.evaluate_case(case) for case in eval_cases
        ]

        total = len(results)
        if total == 0:
            return EvalRunSummary(
                run_id=f"eval_{uuid.uuid4().hex[:12]}",
                mock_mode=self.model_manager.mock,
                total_cases=0,
                avg_source_recall=0.0,
                avg_keyword_hit_rate=0.0,
                avg_faithfulness=0.0,
                avg_relevance=0.0,
                abstention_accuracy=None,
                avg_latency_ms=0.0,
                results=[],
            )

        avg_source_recall = round(
            sum(r.source_recall for r in results) / total, 4
        )
        avg_keyword_hit_rate = round(
            sum(r.keyword_hit_rate for r in results) / total, 4
        )
        avg_faithfulness = round(
            sum(r.faithfulness for r in results) / total, 4
        )
        avg_relevance = round(sum(r.relevance for r in results) / total, 4)
        abstention_flags = [
            r.abstention_correct
            for r in results
            if r.abstention_correct is not None
        ]
        abstention_accuracy = (
            round(
                sum(1 for ok in abstention_flags if ok) / len(abstention_flags),
                4,
            )
            if abstention_flags
            else None
        )
        avg_latency_ms = round(sum(r.latency_ms for r in results) / total, 3)

        summary = EvalRunSummary(
            run_id=f"eval_{uuid.uuid4().hex[:12]}",
            mock_mode=self.model_manager.mock,
            total_cases=total,
            avg_source_recall=avg_source_recall,
            avg_keyword_hit_rate=avg_keyword_hit_rate,
            avg_faithfulness=avg_faithfulness,
            avg_relevance=avg_relevance,
            abstention_accuracy=abstention_accuracy,
            avg_latency_ms=avg_latency_ms,
            results=results,
        )
        logger.info(
            "Completed evaluation run_id=%s (%d cases, recall=%.2f, faith=%.2f, rel=%.2f)",
            summary.run_id,
            total,
            avg_source_recall,
            avg_faithfulness,
            avg_relevance,
        )
        return summary

    @staticmethod
    def export_report(
        summary: EvalRunSummary,
        output_path: Union[str, Path],
    ) -> Path:
        """Write an ``EvalRunSummary`` to a UTF-8 JSON report file."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Exported evaluation report to %s", target)
        return target


__all__ = [
    "build_default_eval_cases",
    "RAGEvaluator",
]
