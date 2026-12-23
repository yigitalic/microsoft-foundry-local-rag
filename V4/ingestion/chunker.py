"""Structure- and metadata-aware hierarchical Parent-Child chunker for V4.0."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from V4.core.config import IngestionConfig
from V4.core.logging_utils import get_logger
from V4.core.schemas import ChunkLevel, ChunkRecord
from V4.ingestion.parsers import ParsedDocument, ParsedSegment

logger = get_logger(__name__)

_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class _WorkingSpan:
    """Internal mutable span used while grouping/splitting parent chunks."""

    content: str
    section_path: str
    page_number: Optional[int]
    line_start: Optional[int]
    line_end: Optional[int]
    metadata: dict[str, Any] = field(default_factory=dict)


def _count_tokens(text: str) -> int:
    """Compute a fast whitespace token estimate (minimum 1 for non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, len(stripped.split()))


def _split_long_text_with_lines(
    text: str,
    max_chars: int,
    line_start: Optional[int],
    line_end: Optional[int],
) -> list[tuple[str, Optional[int], Optional[int]]]:
    """Split a long segment into pieces <= ``max_chars`` preserving line ranges."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [(stripped, line_start, line_end)]

    # 1. Line-aware splitting when line numbers are present or multi-line content exists.
    lines = stripped.splitlines()
    if len(lines) > 1:
        pieces: list[tuple[str, Optional[int], Optional[int]]] = []
        buf: list[str] = []
        buf_len = 0
        cur_start_offset = 0

        for idx, line in enumerate(lines):
            line_len = len(line)
            sep_len = 1 if buf else 0
            if buf and (buf_len + sep_len + line_len > max_chars):
                chunk_text = "\n".join(buf).strip()
                if chunk_text:
                    c_start = (
                        line_start + cur_start_offset
                        if line_start is not None
                        else None
                    )
                    c_end = (
                        min(line_end, line_start + idx - 1)
                        if (line_start is not None and line_end is not None)
                        else (line_start + idx - 1 if line_start is not None else None)
                    )
                    pieces.append((chunk_text, c_start, c_end))
                buf = []
                buf_len = 0
                cur_start_offset = idx

            if line_len > max_chars:
                # Flush buffer first if any, then split oversized single line by sentences/words.
                if buf:
                    chunk_text = "\n".join(buf).strip()
                    if chunk_text:
                        c_start = (
                            line_start + cur_start_offset
                            if line_start is not None
                            else None
                        )
                        c_end = (
                            min(line_end, line_start + idx - 1)
                            if (line_start is not None and line_end is not None)
                            else (
                                line_start + idx - 1 if line_start is not None else None
                            )
                        )
                        pieces.append((chunk_text, c_start, c_end))
                    buf = []
                    buf_len = 0

                this_line = line_start + idx if line_start is not None else None
                for sub in _split_single_block(line, max_chars):
                    pieces.append((sub, this_line, this_line))
                cur_start_offset = idx + 1
            else:
                buf.append(line)
                buf_len += sep_len + line_len

        if buf:
            chunk_text = "\n".join(buf).strip()
            if chunk_text:
                c_start = (
                    line_start + cur_start_offset if line_start is not None else None
                )
                c_end = line_end if line_end is not None else (
                    line_start + len(lines) - 1 if line_start is not None else None
                )
                pieces.append((chunk_text, c_start, c_end))
        return pieces

    # 2. Single-line long block: split at sentence/word boundaries.
    return [
        (part, line_start, line_end)
        for part in _split_single_block(stripped, max_chars)
    ]


def _split_single_block(text: str, max_chars: int) -> list[str]:
    """Split a single block of text <= ``max_chars`` along sentence or word boundaries."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    sentences = [s.strip() for s in _SENTENCE_BREAK_RE.split(stripped) if s.strip()]
    if len(sentences) > 1:
        results: list[str] = []
        buf = ""
        for sentence in sentences:
            if len(sentence) > max_chars:
                if buf:
                    results.append(buf)
                    buf = ""
                results.extend(_split_by_words(sentence, max_chars))
            elif not buf:
                buf = sentence
            elif len(buf) + 1 + len(sentence) <= max_chars:
                buf = f"{buf} {sentence}"
            else:
                results.append(buf)
                buf = sentence
        if buf:
            results.append(buf)
        return results

    return _split_by_words(stripped, max_chars)


def _split_by_words(text: str, max_chars: int) -> list[str]:
    """Split text on whitespace boundaries, hard-cutting only overlong tokens."""
    words = text.split()
    if not words:
        return []
    results: list[str] = []
    buf = ""
    for word in words:
        if len(word) > max_chars:
            if buf:
                results.append(buf)
                buf = ""
            for i in range(0, len(word), max_chars):
                results.append(word[i : i + max_chars])
            continue
        if not buf:
            buf = word
        elif len(buf) + 1 + len(word) <= max_chars:
            buf = f"{buf} {word}"
        else:
            results.append(buf)
            buf = word
    if buf:
        results.append(buf)
    return results


def _sliding_window_split(
    text: str,
    max_chars: int,
    overlap: int,
) -> list[str]:
    """Word-boundary-aware sliding window splitter for child chunks."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]

    chunks: list[str] = []
    total_len = len(stripped)
    pos = 0

    while pos < total_len:
        # Skip leading whitespace at window start.
        while pos < total_len and stripped[pos].isspace():
            pos += 1
        if pos >= total_len:
            break

        end = min(total_len, pos + max_chars)
        if end < total_len:
            # Prefer snapping backward to a newline or space boundary.
            min_snap = pos + max(1, int(max_chars * 0.5))
            snap_nl = stripped.rfind("\n", min_snap, end)
            snap_ws = stripped.rfind(" ", min_snap, end)
            snap = max(snap_nl, snap_ws)
            if snap > pos:
                end = snap

        piece = stripped[pos:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total_len:
            break

        next_pos = max(pos + 1, end - overlap)
        # Align next_pos forward to a word start if it landed mid-word.
        if (
            overlap > 0
            and next_pos > pos
            and next_pos < total_len
            and not stripped[next_pos - 1].isspace()
            and not stripped[next_pos].isspace()
        ):
            ws_idx = stripped.find(" ", next_pos, end)
            if ws_idx != -1 and ws_idx + 1 < total_len:
                next_pos = ws_idx + 1

        if next_pos <= pos:
            next_pos = end
        pos = next_pos

    return chunks


class HierarchicalChunker:
    """Structure-aware Parent-Child chunker preserving document provenance."""

    def __init__(self, config: Optional[IngestionConfig] = None) -> None:
        self.config: IngestionConfig = (
            config.model_copy(deep=True) if config is not None else IngestionConfig()
        )

    def chunk_document(
        self,
        parsed: ParsedDocument,
        document_id: str,
        collection_id: str,
    ) -> tuple[list[ChunkRecord], list[ChunkRecord]]:
        """Generate hierarchical ``(parent_chunks, child_chunks)`` for a document.

        Args:
            parsed: Output of ``parse_file`` or ``SafeWebScraper`` conversion.
            document_id: Target persisted document identifier.
            collection_id: Owning knowledge base collection identifier.

        Returns:
            Tuple ``(parent_chunks, child_chunks)``. Returns ``([], [])`` for
            empty or whitespace-only documents.
        """
        non_empty_segments: list[ParsedSegment] = [
            seg for seg in parsed.segments if seg.content and seg.content.strip()
        ]
        if not non_empty_segments:
            return [], []

        parent_max = int(self.config.parent_chunk_chars)
        child_max = int(self.config.child_chunk_chars)
        child_overlap = int(self.config.child_chunk_overlap)

        # Step 1: Merge small consecutive segments with identical (section_path, page_number),
        # and split segments exceeding parent_chunk_chars.
        working_spans: list[_WorkingSpan] = []

        for seg in non_empty_segments:
            seg_text = seg.content.strip()
            if len(seg_text) > parent_max:
                split_parts = _split_long_text_with_lines(
                    seg_text,
                    max_chars=parent_max,
                    line_start=seg.line_start,
                    line_end=seg.line_end,
                )
                for part_text, l_start, l_end in split_parts:
                    working_spans.append(
                        _WorkingSpan(
                            content=part_text,
                            section_path=seg.section_path,
                            page_number=seg.page_number,
                            line_start=l_start,
                            line_end=l_end,
                            metadata=dict(seg.metadata),
                        )
                    )
                continue

            if working_spans:
                prev = working_spans[-1]
                same_group = (
                    prev.section_path == seg.section_path
                    and prev.page_number == seg.page_number
                )
                if same_group and (len(prev.content) + 2 + len(seg_text) <= parent_max):
                    prev.content = f"{prev.content}\n\n{seg_text}"
                    if prev.line_start is None:
                        prev.line_start = seg.line_start
                    elif seg.line_start is not None:
                        prev.line_start = min(prev.line_start, seg.line_start)
                    if seg.line_end is not None:
                        prev.line_end = (
                            max(prev.line_end, seg.line_end)
                            if prev.line_end is not None
                            else seg.line_end
                        )
                    if seg.metadata:
                        prev.metadata.update(seg.metadata)
                    continue

            working_spans.append(
                _WorkingSpan(
                    content=seg_text,
                    section_path=seg.section_path,
                    page_number=seg.page_number,
                    line_start=seg.line_start,
                    line_end=seg.line_end,
                    metadata=dict(seg.metadata),
                )
            )

        parent_chunks: list[ChunkRecord] = []
        child_chunks: list[ChunkRecord] = []
        child_global_idx = 0

        for p_idx, span in enumerate(working_spans):
            parent_id = f"{document_id}_p_{p_idx}"
            parent_record = ChunkRecord(
                id=parent_id,
                document_id=document_id,
                collection_id=collection_id,
                parent_id=None,
                level=ChunkLevel.PARENT,
                chunk_index=p_idx,
                content=span.content,
                token_count=_count_tokens(span.content),
                section_path=span.section_path,
                page_number=span.page_number,
                line_start=span.line_start,
                line_end=span.line_end,
                source_file=parsed.filename,
                file_type=parsed.file_type,
                metadata=dict(span.metadata),
            )
            parent_chunks.append(parent_record)

            child_pieces = _sliding_window_split(
                span.content,
                max_chars=child_max,
                overlap=child_overlap,
            )
            for piece in child_pieces:
                child_id = f"{document_id}_c_{child_global_idx}"
                child_chunks.append(
                    ChunkRecord(
                        id=child_id,
                        document_id=document_id,
                        collection_id=collection_id,
                        parent_id=parent_id,
                        level=ChunkLevel.CHILD,
                        chunk_index=child_global_idx,
                        content=piece,
                        token_count=_count_tokens(piece),
                        section_path=parent_record.section_path,
                        page_number=parent_record.page_number,
                        line_start=parent_record.line_start,
                        line_end=parent_record.line_end,
                        source_file=parent_record.source_file,
                        file_type=parent_record.file_type,
                        metadata=dict(parent_record.metadata),
                    )
                )
                child_global_idx += 1

        logger.debug(
            "Chunked document '%s' (doc_id=%s): %d parents, %d children",
            parsed.filename,
            document_id,
            len(parent_chunks),
            len(child_chunks),
        )
        return parent_chunks, child_chunks


__all__ = ["HierarchicalChunker"]
