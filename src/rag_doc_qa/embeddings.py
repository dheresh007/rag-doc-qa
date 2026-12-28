"""Embedding providers: a deterministic offline embedder and a real API one.

Both implement the same small protocol, so the vector store and pipeline do
not know which is in use:

- ``HashingEmbedder`` needs no key and no network. It hashes word unigrams
  and bigrams into a fixed-size vector (the classic "hashing trick") with
  sublinear term-frequency weighting. It is lexical rather than semantic —
  it matches shared vocabulary, not synonyms — but it is deterministic,
  which makes demos and tests reproducible and free.
- ``OpenAICompatibleEmbedder`` calls any OpenAI-compatible ``/embeddings``
  endpoint (OpenAI, Azure OpenAI, Ollama, vLLM, LM Studio) configured purely
  through environment variables.

Vectors from different embedders live in different spaces and must never be
mixed in one index; the store records which embedder built it and refuses
queries from another.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from typing import Protocol

_TOKEN = re.compile(r"[a-z0-9]+")

# Words that carry no retrieval signal; dropping them keeps short questions
# ("how many days...") from matching every chunk that says "how".
STOPWORDS = frozenset(
    "a an and are as at be by do does for from how i in is it me my of on or "
    "the to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return list(vector)
    return [v / norm for v in vector]


class Embedder(Protocol):
    name: str
    dimension: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Offline bag-of-words/bigrams hashing embedder (deterministic)."""

    name = "hashing-offline"

    def __init__(self, dimension: int = 512) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        self.dimension = dimension

    def _features(self, text: str) -> Counter[str]:
        tokens = tokenize(text)
        features: Counter[str] = Counter(tokens)
        for first, second in zip(tokens, tokens[1:]):
            features[f"{first} {second}"] += 1
        return features

    def embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for feature, count in self._features(text).items():
            digest = hashlib.md5(feature.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            # Signed hashing: collisions cancel out on average instead of
            # systematically inflating similarity.
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign * (1.0 + math.log(count))
        return normalize(vector)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]


class OpenAICompatibleEmbedder:
    """Embeddings via an OpenAI-compatible HTTP API (standard library only)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"openai-compatible:{model}"
        self.dimension = 0  # learned from the first response

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        # The API may return items out of order; "index" is authoritative.
        items = sorted(body["data"], key=lambda item: item["index"])
        vectors = [normalize([float(v) for v in item["embedding"]]) for item in items]
        if len(vectors) != len(texts):
            raise ValueError(f"Expected {len(texts)} embeddings, got {len(vectors)}")
        self.dimension = len(vectors[0])
        return vectors


def get_embedder(env: dict[str, str] | None = None) -> Embedder:
    """Real embedder when OPENAI_API_KEY is set, offline hashing otherwise."""
    env = os.environ if env is None else env
    api_key = env.get("OPENAI_API_KEY", "").strip()
    if api_key:
        return OpenAICompatibleEmbedder(
            api_key=api_key,
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=env.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        )
    return HashingEmbedder()
