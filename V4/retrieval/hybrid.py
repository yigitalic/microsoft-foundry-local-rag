"""Hybrid Vector + FTS5 BM25 retrieval with weighted RRF and Parent-Child resolution."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from V4.core.config import RetrievalConfig
from V4.core.exceptions import RetrievalError
from V4.core.logging_utils import get_logger
from V4.core.model_manager import FoundryModelManager
from V4.core.schemas import ChunkLevel, ChunkRecord, RetrievedChunk, SearchFilter
from V4.storage.database import DatabaseManager
from V4.storage.vector_index import VectorIndex

logger = get_logger(__name__)


def weighted_rrf(
    ranked_lists: list[tuple[list[tuple[ChunkRecord, float]], float]],
    rrf_k: int = 60,
) -> list[tuple[ChunkRecord, float]]:
    """Fuse multiple ranked chunk lists using weighted Reciprocal Rank Fusion.

    Applies ``score(chunk_id) += weight / (rrf_k + rank)`` using 1-based ranks.

    Args:
        ranked_lists: Sequence of ``(ranked_chunks, weight)`` pairs.
        rrf_k: Smoothing constant (must be >= 1).

    Returns:
        List of ``(ChunkRecord, rrf_score)`` sorted descending by fused score.

    Raises:
        RetrievalError: If ``rrf_k < 1``.
    """
    if rrf_k < 1:
        raise RetrievalError(
            f"rrf_k must be >= 1, got {rrf_k}.",
            details={"rrf_k": rrf_k},
        )

    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, ChunkRecord] = {}

    for ranked_list, weight in ranked_lists:
        if not ranked_list or weight <= 0.0:
            continue
        seen_in_list: set[str] = set()
        rank = 0
        for chunk, _raw_score in ranked_list:
            if chunk.id in seen_in_list:
                continue
            seen_in_list.add(chunk.id)
            rank += 1
            fused_scores[chunk.id] = fused_scores.get(chunk.id, 0.0) + (
                float(weight) / float(rrf_k + rank)
            )
            if chunk.id not in chunk_by_id:
                chunk_by_id[chunk.id] = chunk

    results = [(chunk_by_id[cid], score) for cid, score in fused_scores.items()]
    results.sort(key=lambda item: (-item[1], item[0].id))
    return results


def _estimate_chunk_tokens(chunk: ChunkRecord) -> int:
    """Return stored token_count or a fast whitespace word estimate."""
    if chunk.token_count > 0:
        return int(chunk.token_count)
    words = chunk.content.split()
    return max(1, len(words))


def enforce_token_budget(
    chunks: list[RetrievedChunk],
    max_context_tokens: int,
) -> list[RetrievedChunk]:
    """Trim retrieved chunks so total tokens stay within ``max_context_tokens``.

    Always preserves at least the first chunk, truncating its text if that single
    chunk exceeds the budget on its own.
    """
    if not chunks:
        return []
    budget = max(1, int(max_context_tokens))
    selected: list[RetrievedChunk] = []
    used_tokens = 0

    for idx, item in enumerate(chunks):
        tokens = _estimate_chunk_tokens(item.chunk)
        if idx == 0 and tokens > budget:
            words = item.chunk.content.split()
            truncated_text = " ".join(words[:budget])
            if not truncated_text:
                truncated_text = item.chunk.content[: budget * 4]
            truncated_chunk = item.chunk.model_copy(
                update={
                    "content": truncated_text,
                    "token_count": min(tokens, budget),
                }
            )
            selected.append(item.model_copy(update={"chunk": truncated_chunk}))
            used_tokens = budget
            break

        if used_tokens + tokens > budget:
            break

        selected.append(item)
        used_tokens += tokens

    return selected


def _dedupe_queries(queries: list[str]) -> list[str]:
    """Return non-empty queries deduplicated case-insensitively preserving order."""
    unique: list[str] = []
    seen: set[str] = set()
    for raw in queries:
        cleaned = " ".join(raw.strip().split())
        if not cleaned:
            continue
        key = cleaned.replace("İ", "i").lower()
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


def _diversify_by_document(candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Reorder candidates round-robin across distinct ``document_id`` groups."""
    if len(candidates) <= 1:
        return list(candidates)

    buckets: dict[str, list[RetrievedChunk]] = defaultdict(list)
    doc_order: list[str] = []
    for item in candidates:
        doc_id = item.chunk.document_id
        if doc_id not in buckets:
            doc_order.append(doc_id)
        buckets[doc_id].append(item)

    diversified: list[RetrievedChunk] = []
    while any(buckets[doc_id] for doc_id in doc_order):
        for doc_id in doc_order:
            if buckets[doc_id]:
                diversified.append(buckets[doc_id].pop(0))
    return diversified


class HybridRetriever:
    """Hybrid Vector + FTS5 BM25 retriever with RRF, Parent-Child, and neighbor expansion."""

    def __init__(
        self,
        db: DatabaseManager,
        vector_index: VectorIndex,
        model_manager: FoundryModelManager,
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.db: DatabaseManager = db
        self.vector_index: VectorIndex = vector_index
        self.model_manager: FoundryModelManager = model_manager
        self.config: RetrievalConfig = (
            config.model_copy(deep=True) if config is not None else RetrievalConfig()
        )

    def retrieve(
        self,
        query: str,
        filters: Optional[SearchFilter] = None,
        expanded_queries: Optional[list[str]] = None,
        hyde_document: Optional[str] = None,
        top_k: Optional[int] = None,
        expand_neighbors: bool = True,
        diversify_documents: bool = False,
    ) -> tuple[list[RetrievedChunk], dict[str, int]]:
        """Execute hybrid retrieval, Parent-Child resolution, neighbor expansion, and budgeting.

        Args:
            query: Primary search query.
            filters: Optional ``SearchFilter`` constraints.
            expanded_queries: Optional additional query variants from MultiQueryGenerator.
            hyde_document: Optional hypothetical document passage for dense search.
            top_k: Optional override for number of primary parent candidates.
            expand_neighbors: Whether to expand top parents with adjacent sibling chunks.
            diversify_documents: Whether to round-robin across documents for synthesis.

        Returns:
            Tuple of ``(retrieved_parent_chunks, stats_dict)`` where ``stats_dict``
            contains at least ``child_candidates`` and ``parent_candidates``.

        Raises:
            RetrievalError: If embedding, vector search, or FTS5 search fails.
        """
        cleaned_query = " ".join(query.strip().split())
        if not cleaned_query:
            return [], {"child_candidates": 0, "parent_candidates": 0}

        lexical_queries = _dedupe_queries(
            [cleaned_query] + (list(expanded_queries) if expanded_queries else [])
        )
        vector_texts = list(lexical_queries)
        if hyde_document and hyde_document.strip():
            vector_texts = _dedupe_queries(vector_texts + [hyde_document])

        # 1. Batched dense vector search across child chunks
        vector_best: dict[str, tuple[ChunkRecord, float]] = {}
        try:
            embeddings = self.model_manager.embed(vector_texts)
            for idx in range(len(vector_texts)):
                hits = self.vector_index.search(
                    query_vector=embeddings[idx],
                    filters=filters,
                    top_k=self.config.vector_top_k,
                    min_score=0.0,
                    level=ChunkLevel.CHILD,
                )
                for chunk, score in hits:
                    prev = vector_best.get(chunk.id)
                    if prev is None or score > prev[1]:
                        vector_best[chunk.id] = (chunk, float(score))
        except Exception as exc:
            raise RetrievalError(
                f"Vector retrieval failed: {exc}",
                details={"query": cleaned_query, "error_type": type(exc).__name__},
            ) from exc

        vector_ranked = sorted(
            vector_best.values(),
            key=lambda item: (-item[1], item[0].id),
        )

        # 2. FTS5 BM25 lexical search across child chunks
        bm25_best: dict[str, tuple[ChunkRecord, float]] = {}
        try:
            for q_text in lexical_queries:
                fts_hits = self.db.search_fts(
                    query=q_text,
                    filters=filters,
                    level=ChunkLevel.CHILD,
                    top_k=self.config.bm25_top_k,
                )
                for chunk, score in fts_hits:
                    prev = bm25_best.get(chunk.id)
                    if prev is None or score > prev[1]:
                        bm25_best[chunk.id] = (chunk, float(score))
        except Exception as exc:
            raise RetrievalError(
                f"FTS5 BM25 retrieval failed: {exc}",
                details={"query": cleaned_query, "error_type": type(exc).__name__},
            ) from exc

        bm25_ranked = sorted(
            bm25_best.values(),
            key=lambda item: (-item[1], item[0].id),
        )

        # 3. Weighted RRF fusion on child candidates
        fused_children = weighted_rrf(
            ranked_lists=[
                (vector_ranked, self.config.vector_weight),
                (bm25_ranked, self.config.bm25_weight),
            ],
            rrf_k=self.config.rrf_k,
        )
        child_count = len(fused_children)
        if not fused_children:
            return [], {"child_candidates": 0, "parent_candidates": 0}

        # 4. Parent-Child resolution
        parent_groups: dict[str, dict[str, object]] = {}
        parent_ids_to_fetch: list[str] = []
        standalone_children: dict[str, ChunkRecord] = {}

        for child, rrf_score in fused_children:
            target_id = child.parent_id if child.parent_id else child.id
            vec_score = vector_best[child.id][1] if child.id in vector_best else 0.0
            bm25_score = bm25_best[child.id][1] if child.id in bm25_best else 0.0

            if target_id not in parent_groups:
                parent_groups[target_id] = {
                    "vector_score": vec_score,
                    "bm25_score": bm25_score,
                    "rrf_score": rrf_score,
                    "matched_child_ids": [child.id],
                }
                if child.parent_id:
                    parent_ids_to_fetch.append(child.parent_id)
                else:
                    standalone_children[child.id] = child
            else:
                grp = parent_groups[target_id]
                grp["vector_score"] = max(float(grp["vector_score"]), vec_score)
                grp["bm25_score"] = max(float(grp["bm25_score"]), bm25_score)
                grp["rrf_score"] = max(float(grp["rrf_score"]), rrf_score)
                child_ids = grp["matched_child_ids"]
                if isinstance(child_ids, list) and child.id not in child_ids:
                    child_ids.append(child.id)

        try:
            fetched_parents = self.db.get_chunks_by_ids(parent_ids_to_fetch)
        except Exception as exc:
            raise RetrievalError(
                f"Failed to resolve parent chunks: {exc}",
                details={"parent_count": len(parent_ids_to_fetch)},
            ) from exc

        resolved_map: dict[str, ChunkRecord] = {p.id: p for p in fetched_parents}
        resolved_map.update(standalone_children)

        # Fallback if a parent_id was missing in DB: keep first matched child
        child_lookup = {c.id: c for c, _ in fused_children}
        parent_candidates: list[RetrievedChunk] = []
        for target_id, grp in parent_groups.items():
            matched_ids = list(grp["matched_child_ids"])  # type: ignore[arg-type]
            chunk_obj = resolved_map.get(target_id)
            if chunk_obj is None and matched_ids:
                chunk_obj = child_lookup.get(matched_ids[0])
            if chunk_obj is None:
                continue
            rrf_val = float(grp["rrf_score"])
            parent_candidates.append(
                RetrievedChunk(
                    chunk=chunk_obj,
                    vector_score=round(float(grp["vector_score"]), 6),
                    bm25_score=round(float(grp["bm25_score"]), 6),
                    rrf_score=round(rrf_val, 6),
                    final_score=round(rrf_val, 6),
                    matched_child_ids=matched_ids,
                    expanded_from_neighbors=False,
                )
            )

        parent_candidates.sort(
            key=lambda rc: (-rc.rrf_score, -rc.vector_score, rc.chunk.id)
        )
        if diversify_documents:
            parent_candidates = _diversify_by_document(parent_candidates)

        parent_count = len(parent_candidates)
        target_k = self.config.final_top_k if top_k is None else max(1, int(top_k))
        selected = parent_candidates[:target_k]

        # 5. Neighbor window expansion
        if expand_neighbors and self.config.neighbor_window > 0 and selected:
            expanded: list[RetrievedChunk] = list(selected)
            seen_ids: set[str] = {rc.chunk.id for rc in expanded}
            for seed in selected:
                try:
                    neighbors = self.db.get_neighbor_chunks(
                        seed.chunk,
                        window=self.config.neighbor_window,
                    )
                except Exception as exc:
                    logger.warning(
                        "Neighbor expansion failed for chunk '%s': %s",
                        seed.chunk.id,
                        exc,
                    )
                    continue
                for neighbor in neighbors:
                    if neighbor.id in seen_ids:
                        continue
                    seen_ids.add(neighbor.id)
                    derived_score = round(seed.final_score * 0.5, 6)
                    expanded.append(
                        RetrievedChunk(
                            chunk=neighbor,
                            vector_score=0.0,
                            bm25_score=0.0,
                            rrf_score=derived_score,
                            final_score=derived_score,
                            matched_child_ids=[],
                            expanded_from_neighbors=True,
                        )
                    )
            selected = expanded

        # 6. Token budget enforcement
        budgeted = enforce_token_budget(
            selected,
            max_context_tokens=self.config.max_context_tokens,
        )

        stats = {
            "child_candidates": child_count,
            "parent_candidates": parent_count,
        }
        return budgeted, stats

    def retrieve_diverse_for_synthesis(
        self,
        query: str,
        filters: Optional[SearchFilter] = None,
        expanded_queries: Optional[list[str]] = None,
        top_k: Optional[int] = None,
        expand_neighbors: bool = False,
    ) -> tuple[list[RetrievedChunk], dict[str, int]]:
        """Retrieve document-diversified parent chunks suitable for multi-doc synthesis."""
        return self.retrieve(
            query=query,
            filters=filters,
            expanded_queries=expanded_queries,
            hyde_document=None,
            top_k=top_k,
            expand_neighbors=expand_neighbors,
            diversify_documents=True,
        )


__all__ = [
    "weighted_rrf",
    "enforce_token_budget",
    "HybridRetriever",
]
