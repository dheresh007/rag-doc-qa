"""RAG document Q&A: chunk, embed, retrieve, answer with citations."""

from .rag import Answer, IndexResult, RagPipeline

__all__ = ["Answer", "IndexResult", "RagPipeline"]
__version__ = "0.1.0"
