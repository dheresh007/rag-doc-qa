"""Document loading: read plain-text and Markdown files from disk.

Loading is deliberately dumb — no chunking or cleaning happens here — so the
chunker can be tested in isolation and other input formats (PDF text, a wiki
export, a database) can be added without touching the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class Document:
    """One source document, exactly as read."""

    source: str  # file name, used in citations
    path: str  # full path it was read from
    text: str


def load_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8-sig")
    return Document(source=path.name, path=str(path), text=text)


def load_documents(target: str | Path) -> list[Document]:
    """Load a single file, or every supported file under a directory.

    Directory loading is recursive and sorted by path so indexing order (and
    therefore chunk ids) is deterministic across runs and machines.
    """
    target = Path(target)
    if target.is_file():
        return [load_document(target)]
    if target.is_dir():
        files = sorted(
            p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )
        return [load_document(p) for p in files]
    raise FileNotFoundError(f"No such file or directory: {target}")
