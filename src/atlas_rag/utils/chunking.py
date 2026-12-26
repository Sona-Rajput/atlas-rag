"""Deterministic text chunking and sequence batching utilities."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


def chunked[T](items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    """Yield fixed-size slices from a sequence."""
    for idx in range(0, len(items), size):
        yield items[idx : idx + size]


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A single text chunk extracted from a document."""

    chunk_index: int
    text: str
    page_number: int | None = None


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    page_number: int | None = None,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping chunks preferring natural word/sentence breaks."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    normalized = text.strip()
    if not normalized:
        return []

    chunks: list[TextChunk] = []
    start = 0
    text_len = len(normalized)
    idx = start_index

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = normalized[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind(" "))
            if split_at > chunk_size // 2:
                end = start + split_at + 1

        segment = normalized[start:end].strip()
        if segment:
            chunks.append(TextChunk(chunk_index=idx, text=segment, page_number=page_number))
            idx += 1

        if end >= text_len:
            break
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks
