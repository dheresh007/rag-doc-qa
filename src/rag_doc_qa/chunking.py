"""Split documents into overlapping, paragraph-aware chunks.

Chunking decides what the retriever can find, so it is kept explicit and
testable rather than hidden inside a framework:

- Paragraphs are the unit of packing; a chunk never starts mid-paragraph
  unless a single paragraph is longer than the chunk budget.
- Oversized paragraphs fall back to sentence packing, then to a hard
  character split for pathological input (one giant unbroken line).
- Consecutive chunks overlap by roughly ``overlap_chars`` so an answer that
  straddles a boundary is still fully contained in at least one chunk.
- The current Markdown heading is tracked per chunk, which makes citations
  readable ("handbook.md > Remote work") and gives the answer model context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .documents import Document

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<source>#<index>", stable for a given input set
    source: str
    heading: str  # nearest Markdown heading above the chunk, "" if none
    index: int  # position within its source document
    text: str

    @property
    def citation_label(self) -> str:
        return f"{self.source} > {self.heading}" if self.heading else self.source


def _paragraphs(text: str) -> list[tuple[str, str]]:
    """Return (heading, paragraph) pairs; heading lines set context, not content."""
    pairs: list[tuple[str, str]] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            paragraph = " ".join(line.strip() for line in buffer).strip()
            if paragraph:
                pairs.append((heading, paragraph))
            buffer.clear()

    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        if match:
            flush()
            heading = match.group(2)
        elif line.strip():
            buffer.append(line)
        else:
            flush()
    flush()
    return pairs


def _split_oversized(paragraph: str, max_chars: int) -> list[str]:
    """Split one long paragraph on sentence boundaries, hard-split as a last resort."""
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE.split(paragraph):
        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars))
        elif current and len(current) + 1 + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """Last ~overlap_chars of text, trimmed forward to a sentence or word boundary."""
    if overlap_chars <= 0 or len(text) <= overlap_chars:
        return text if overlap_chars > 0 else ""
    tail = text[-overlap_chars:]
    boundary = max(tail.rfind(". "), tail.rfind(" "))
    return tail[boundary + 1 :].strip() if boundary >= 0 else tail.strip()


def chunk_document(
    document: Document, max_chars: int = 900, overlap_chars: int = 150
) -> list[Chunk]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars")

    # Flatten to (heading, piece) where every piece fits the budget.
    pieces: list[tuple[str, str]] = []
    for heading, paragraph in _paragraphs(document.text):
        if len(paragraph) <= max_chars:
            pieces.append((heading, paragraph))
        else:
            pieces.extend((heading, piece) for piece in _split_oversized(paragraph, max_chars))

    chunks: list[Chunk] = []
    current_heading = ""
    current_text = ""

    def emit() -> None:
        if current_text.strip():
            chunks.append(
                Chunk(
                    chunk_id=f"{document.source}#{len(chunks)}",
                    source=document.source,
                    heading=current_heading,
                    index=len(chunks),
                    text=current_text.strip(),
                )
            )

    for heading, piece in pieces:
        # A heading change starts a fresh chunk: mixing sections hurts both
        # retrieval precision and citation clarity.
        if current_text and (heading != current_heading or len(current_text) + 2 + len(piece) > max_chars):
            emit()
            tail = _overlap_tail(current_text, overlap_chars) if heading == current_heading else ""
            current_text = f"{tail}\n\n{piece}" if tail else piece
            current_heading = heading
        else:
            current_text = f"{current_text}\n\n{piece}" if current_text else piece
            current_heading = heading
    emit()
    return chunks


def chunk_documents(
    documents: list[Document], max_chars: int = 900, overlap_chars: int = 150
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_chars=max_chars, overlap_chars=overlap_chars))
    return chunks
