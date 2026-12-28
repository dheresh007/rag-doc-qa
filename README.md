# rag-doc-qa

Retrieval-augmented document Q&A: index a folder of Markdown/text documents,
ask questions in plain English, and get answers grounded in the source text
with citations to the exact section each claim came from.

It runs end to end with no API key and no third-party packages — Python
standard library only. Set `OPENAI_API_KEY` and the same code switches to a
real embedding model and LLM through any OpenAI-compatible endpoint. When
those services fail, the system degrades instead of erroring: indexing falls
back to the offline embedder, query-time embedding failures fall back to
keyword search, and LLM failures fall back to extractive answers. Every
answer is stamped with which providers actually produced it.

## How it works

```
documents (.md/.txt)
   │  documents.py   load files, deterministically ordered
   ▼
chunking.py          paragraph-aware chunks, ~900 chars, 150-char overlap,
                     Markdown heading tracked per chunk
   │  embeddings.py  hashing embedder (offline) or OpenAI-compatible API
   ▼
store.py             in-memory vectors, cosine search, JSON persistence,
                     refuses queries from a different embedder
   │  rag.py         retrieve top-k, refuse if nothing clears the
   ▼                 relevance floor, answer with citations
llm.py               extractive offline answerer or OpenAI-compatible LLM
```

Design choices worth noting:

- **Chunking is explicit, not framework-hidden.** Paragraphs are the packing
  unit; oversized paragraphs split on sentence boundaries; a heading change
  starts a fresh chunk so citations stay precise. Overlap keeps answers that
  straddle a boundary retrievable.
- **The offline embedder is honest about what it is.** It hashes word
  unigrams and bigrams into a 512-dimension vector (signed hashing,
  sublinear term frequency). That is lexical matching, not semantic
  understanding — but it is deterministic, free, and makes tests and demos
  reproducible. The real embedder is one environment variable away.
- **Vectors from different embedders never mix.** The index records which
  embedder built it; adding or querying with another embedder's vectors is
  refused, because cross-space cosine similarity fails silently.
- **Refusal over guessing.** If no retrieved chunk clears the relevance
  floor, the system says it could not find an answer rather than answering
  from weak matches.
- **Citations are part of the contract.** Both answer providers cite
  passages as `[1]`, `[2]`, ... and the CLI prints the source file, section
  heading, and retrieval score for each.

## Quick start

No installation needed (Python 3.10+):

```bash
git clone https://github.com/dheresh007/rag-doc-qa.git
cd rag-doc-qa
PYTHONPATH=src python -m rag_doc_qa demo
```

The demo indexes the sample documents in `data/sample_docs/` (an employee
handbook, an API guide, an onboarding checklist) and asks four questions,
including one the documents cannot answer. See
[`examples/sample_output.md`](examples/sample_output.md).

Ask your own question, or index your own documents:

```bash
PYTHONPATH=src python -m rag_doc_qa ask "How many remote days do we get?"
PYTHONPATH=src python -m rag_doc_qa index path/to/your/docs --save-index index.json
PYTHONPATH=src python -m rag_doc_qa ask "Your question" --index index.json
```

## Real LLM mode

```bash
export OPENAI_API_KEY=<your key>
export OPENAI_BASE_URL=https://api.openai.com/v1   # optional; any compatible endpoint
export OPENAI_MODEL=gpt-4o-mini                    # optional
export OPENAI_EMBEDDING_MODEL=text-embedding-3-small  # optional
PYTHONPATH=src python -m rag_doc_qa demo
```

Because both providers speak the OpenAI API format, this also works with
Azure OpenAI, Ollama, vLLM, and LM Studio by changing `OPENAI_BASE_URL`.
Note that an index built with one embedder must be rebuilt before querying
with another — the store enforces this.

## Tests

```bash
pip install -r requirements.txt   # pytest only; the project itself has no dependencies
pytest
# or, without installing anything:
PYTHONPATH=src python -m unittest discover -s tests
```

24 tests cover chunking (headings, overlap, oversized input), both embedders
(including API response reordering, with HTTP stubbed), the vector store
(ranking, embedder-mismatch refusal, persistence), and the full pipeline
(grounded cited answers, refusal, and all three fallback paths).

## Limitations and next steps

- Brute-force cosine search is O(n) per query — right for thousands of
  chunks; the store interface is the seam for pgvector or FAISS at scale.
- The offline embedder matches vocabulary, not meaning; synonym-heavy
  questions need the real embedding model (or hybrid keyword+vector ranking).
- Input is `.txt`/`.md` only; PDF and HTML loaders would slot into
  `documents.py` without touching the rest.
- No reranking or query rewriting yet — both are natural additions between
  retrieval and answering, and both are measurable against a small golden
  question set.
