"""Inline [k] citation builder, extractor, and verifier for grounded RAG answers."""

from __future__ import annotations

import re

from V4.core.schemas import ChunkRecord, Citation, RetrievedChunk

_CITATION_INDEX_RE = re.compile(r"\[(\d+)\]")


class CitationVerifier:
    """Build numbered context prompts and verify inline ``[k]`` citations."""

    def __init__(self, max_snippet_chars: int = 240) -> None:
        self.max_snippet_chars: int = max(40, int(max_snippet_chars))

    @staticmethod
    def get_clean_text(chunk: ChunkRecord) -> str:
        """Prefer un-prefixed ``metadata['raw_content']`` when contextual enrichment was used."""
        raw = chunk.metadata.get("raw_content")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        return chunk.content.strip()

    def build_numbered_context(self, chunks: list[RetrievedChunk]) -> str:
        """Format retrieved chunks as 1-based ``[k]`` numbered context blocks."""
        if not chunks:
            return ""

        blocks: list[str] = []
        for idx, rc in enumerate(chunks, start=1):
            source_label = rc.chunk.source_file or rc.chunk.document_id
            section = rc.chunk.section_path.strip()
            if section:
                header = f"[{idx}] (Kaynak: {source_label} | Bölüm: {section})"
            else:
                header = f"[{idx}] (Kaynak: {source_label})"
            body = self.get_clean_text(rc.chunk)
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks)

    def extract_citation_indices(self, answer: str) -> list[int]:
        """Extract unique 1-based inline integer citation markers in order of appearance."""
        if not answer:
            return []
        indices: list[int] = []
        seen: set[int] = set()
        for match in _CITATION_INDEX_RE.finditer(answer):
            idx = int(match.group(1))
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
        return indices

    def verify_and_build_citations(
        self,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[Citation], list[int]]:
        """Validate all ``[k]`` citations in ``answer`` against ``chunks``.

        Returns:
            Tuple ``(citations, invalid_indices)`` where valid references have
            ``verified=True`` and out-of-range references are both recorded in
            ``invalid_indices`` and surfaced as ``verified=False`` entries.
        """
        indices = self.extract_citation_indices(answer)
        citations: list[Citation] = []
        invalid_indices: list[int] = []

        for idx in indices:
            if 1 <= idx <= len(chunks):
                rc = chunks[idx - 1]
                clean_text = self.get_clean_text(rc.chunk)
                compact = " ".join(clean_text.split())
                snippet = (
                    compact[: self.max_snippet_chars].rstrip() + "..."
                    if len(compact) > self.max_snippet_chars
                    else compact
                )
                citations.append(
                    Citation(
                        index=idx,
                        chunk_id=rc.chunk.id,
                        document_id=rc.chunk.document_id,
                        source_file=rc.chunk.source_file,
                        section_path=rc.chunk.section_path,
                        page_number=rc.chunk.page_number,
                        line_start=rc.chunk.line_start,
                        line_end=rc.chunk.line_end,
                        snippet=snippet,
                        score=round(float(rc.final_score), 6),
                        verified=True,
                    )
                )
            else:
                invalid_indices.append(idx)
                citations.append(
                    Citation(
                        index=idx,
                        chunk_id="",
                        document_id="",
                        source_file="",
                        section_path="",
                        snippet="",
                        score=0.0,
                        verified=False,
                    )
                )

        return citations, invalid_indices


__all__ = ["CitationVerifier"]
