"""A small in-memory vector store with JSON persistence.

Brute-force cosine search over normalized vectors: O(n) per query, which is
the right trade-off at this scale (thousands of chunks answer in
milliseconds) and keeps the retrieval math visible instead of hidden inside
a vector database. The interface — add chunks with vectors, search by
vector, save/load — is the seam where pgvector, FAISS, or a hosted index
would slot in for a larger corpus.

The store records which embedder built the index. Querying with vectors from
a different embedder is refused, because cosine similarity across embedding
spaces is meaningless and would fail silently.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import Chunk
from .embeddings import tokenize


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float  # cosine similarity in [-1, 1]; higher is more relevant


@dataclass
class _Entry:
    chunk: Chunk
    vector: list[float]


class VectorStore:
    def __init__(self, embedder_name: str = "", dimension: int = 0) -> None:
        self.embedder_name = embedder_name
        self.dimension = dimension
        self._entries: list[_Entry] = []

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def chunks(self) -> list[Chunk]:
        return [entry.chunk for entry in self._entries]

    def add(self, chunks: list[Chunk], vectors: list[list[float]], embedder_name: str) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        if not chunks:
            return
        dimension = len(vectors[0])
        if any(len(v) != dimension for v in vectors):
            raise ValueError("All vectors must share one dimension")
        if self._entries and (embedder_name != self.embedder_name or dimension != self.dimension):
            raise ValueError(
                f"Index was built with {self.embedder_name!r} ({self.dimension}d); "
                f"refusing vectors from {embedder_name!r} ({dimension}d). Rebuild the index."
            )
        self.embedder_name = embedder_name
        self.dimension = dimension
        self._entries.extend(_Entry(chunk=c, vector=list(v)) for c, v in zip(chunks, vectors))

    def search(self, query_vector: list[float], top_k: int = 4) -> list[SearchHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self._entries and len(query_vector) != self.dimension:
            raise ValueError(
                f"Query vector is {len(query_vector)}d but the index is {self.dimension}d "
                f"({self.embedder_name}). Rebuild the index with the current embedder."
            )
        hits = [
            SearchHit(chunk=entry.chunk, score=_cosine(query_vector, entry.vector))
            for entry in self._entries
        ]
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def lexical_search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        """Degraded keyword retrieval, used when query embedding is unavailable.

        Scores chunks by the share of distinct query terms they contain, so
        the system can still answer (with a note) instead of failing outright
        when an embeddings API is down.
        """
        terms = set(tokenize(query))
        if not terms:
            return []
        hits = []
        for entry in self._entries:
            chunk_terms = set(tokenize(entry.chunk.text))
            score = len(terms & chunk_terms) / len(terms)
            if score > 0:
                hits.append(SearchHit(chunk=entry.chunk, score=score))
        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def save(self, path: str | Path) -> None:
        payload = {
            "embedder_name": self.embedder_name,
            "dimension": self.dimension,
            "entries": [
                {"chunk": asdict(entry.chunk), "vector": entry.vector} for entry in self._entries
            ],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls(embedder_name=payload["embedder_name"], dimension=payload["dimension"])
        store._entries = [
            _Entry(chunk=Chunk(**entry["chunk"]), vector=[float(v) for v in entry["vector"]])
            for entry in payload["entries"]
        ]
        return store


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)
