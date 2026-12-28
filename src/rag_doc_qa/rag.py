"""Pipeline orchestration: index documents, then answer with citations.

Failure handling is the point of this layer:

- If the real embedder fails while indexing, the whole index is rebuilt with
  the offline embedder (vectors from two embedders must never mix) and the
  result says so.
- If query embedding fails at ask time, retrieval degrades to keyword search
  over the stored chunks instead of erroring.
- If the LLM fails, the extractive mock answers and the provider stamp
  records the fallback.
- If retrieval finds nothing relevant enough, the system refuses rather
  than answering from weak matches — a grounded "I don't know" beats a
  confident guess.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .chunking import chunk_documents
from .documents import load_documents
from .embeddings import Embedder, HashingEmbedder, get_embedder
from .llm import AnswerProvider, MockLLM, get_answer_provider
from .store import SearchHit, VectorStore

logger = logging.getLogger(__name__)

# Cosine floor for "relevant enough to answer from". Calibrated for the
# offline hashing embedder, where on-topic chunks score well above this and
# unrelated ones near zero; real embedding models usually want a higher bar.
DEFAULT_MIN_SCORE = 0.08
# Keyword fallback scores are term-coverage fractions, a different scale:
# require at least a third of the question's terms to appear in a chunk.
DEFAULT_MIN_LEXICAL_SCORE = 0.34

REFUSAL = (
    "I could not find anything in the indexed documents that answers that. "
    "Try rephrasing, or index documents that cover the topic."
)


@dataclass
class IndexResult:
    documents: int
    chunks: int
    embedder_name: str
    fell_back: bool = False


@dataclass
class Answer:
    question: str
    text: str
    citations: list[SearchHit] = field(default_factory=list)
    embedder_name: str = ""
    answer_provider: str = ""
    retrieval_mode: str = "vector"  # "vector" or "lexical-fallback"
    refused: bool = False

    def format(self) -> str:
        lines = [self.text]
        if self.citations:
            lines.append("")
            lines.append("Sources:")
            for position, hit in enumerate(self.citations, start=1):
                lines.append(f"  [{position}] {hit.chunk.citation_label} (score {hit.score:.3f})")
        lines.append("")
        lines.append(
            f"(embedder: {self.embedder_name} | answer: {self.answer_provider} "
            f"| retrieval: {self.retrieval_mode})"
        )
        return "\n".join(lines)


class RagPipeline:
    def __init__(
        self,
        embedder: Embedder | None = None,
        answer_provider: AnswerProvider | None = None,
        store: VectorStore | None = None,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        self.embedder = embedder if embedder is not None else get_embedder()
        self.answer_provider = (
            answer_provider if answer_provider is not None else get_answer_provider()
        )
        self.store = store if store is not None else VectorStore()
        self.min_score = min_score

    def index(self, target: str, max_chars: int = 900, overlap_chars: int = 150) -> IndexResult:
        documents = load_documents(target)
        if not documents:
            raise ValueError(f"No supported documents (.txt/.md) found under {target}")
        chunks = chunk_documents(documents, max_chars=max_chars, overlap_chars=overlap_chars)
        if not chunks:
            raise ValueError(f"Documents under {target} produced no chunks (empty files?)")
        # Citations show the heading for context, so embed it with the text
        # (twice, to weight it): a chunk under "Remote work" should match
        # "remote" even if the body never repeats the word.
        texts = [
            f"{chunk.heading} {chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text
            for chunk in chunks
        ]

        fell_back = False
        try:
            vectors = self.embedder.embed(texts)
        except Exception:
            if isinstance(self.embedder, HashingEmbedder):
                raise
            logger.exception("Embedder %s failed; rebuilding index offline", self.embedder.name)
            self.embedder = HashingEmbedder()
            vectors = self.embedder.embed(texts)
            fell_back = True

        self.store = VectorStore()
        self.store.add(chunks, vectors, embedder_name=self.embedder.name)
        return IndexResult(
            documents=len(documents),
            chunks=len(chunks),
            embedder_name=self.embedder.name,
            fell_back=fell_back,
        )

    def ask(self, question: str, top_k: int = 4) -> Answer:
        if len(self.store) == 0:
            raise ValueError("Nothing is indexed yet; call index() or load an index first.")
        if not question.strip():
            raise ValueError("Question must not be empty.")

        retrieval_mode = "vector"
        min_score = self.min_score
        try:
            query_vector = self.embedder.embed([question])[0]
            hits = self.store.search(query_vector, top_k=top_k)
        except Exception:
            logger.exception("Query embedding failed; falling back to keyword search")
            hits = self.store.lexical_search(question, top_k=top_k)
            retrieval_mode = "lexical-fallback"
            min_score = DEFAULT_MIN_LEXICAL_SCORE

        relevant = [hit for hit in hits if hit.score >= min_score]
        if not relevant:
            return Answer(
                question=question,
                text=REFUSAL,
                embedder_name=self.store.embedder_name,
                answer_provider=self.answer_provider.name,
                retrieval_mode=retrieval_mode,
                refused=True,
            )

        provider_name = self.answer_provider.name
        try:
            text = self.answer_provider.answer(question, relevant)
        except Exception:
            if isinstance(self.answer_provider, MockLLM):
                raise
            logger.exception("LLM %s failed; answering extractively", provider_name)
            text = MockLLM().answer(question, relevant)
            provider_name = f"{provider_name}->mock-fallback"

        return Answer(
            question=question,
            text=text,
            citations=relevant,
            embedder_name=self.store.embedder_name,
            answer_provider=provider_name,
            retrieval_mode=retrieval_mode,
        )
