"""Answer generation: extractive offline answers, or a real LLM.

The contract for both providers is the same — answer only from the retrieved
passages and cite them as [1], [2], ... — because in RAG the citation is
what makes an answer checkable.

- ``MockLLM`` is extractive: it picks the sentences from the retrieved
  chunks that best match the question and stitches them together with
  citations. It cannot hallucinate, because every word comes from a source
  chunk; it also cannot synthesize across passages the way an LLM can.
- ``OpenAICompatibleLLM`` sends the passages to any OpenAI-compatible
  chat-completions endpoint with a grounded-answer system prompt. If the
  call fails for any reason, the pipeline falls back to ``MockLLM`` and
  stamps the answer so the degradation is visible, never silent.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import Protocol

from .embeddings import tokenize
from .store import SearchHit

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided. "
    "Cite every claim with the passage number in square brackets, e.g. [1]. "
    "If the passages do not contain the answer, say so plainly instead of guessing. "
    "Keep the answer concise."
)


class AnswerProvider(Protocol):
    name: str

    def answer(self, question: str, hits: list[SearchHit]) -> str: ...


class MockLLM:
    """Deterministic extractive answerer; runs with no key and no network."""

    name = "mock-extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        question_terms = set(tokenize(question))
        scored: list[tuple[float, int, str]] = []
        for position, hit in enumerate(hits, start=1):
            for sentence in _SENTENCE.split(hit.chunk.text.replace("\n", " ")):
                sentence = sentence.strip()
                if not sentence:
                    continue
                overlap = len(question_terms & set(tokenize(sentence)))
                # Retrieval score breaks ties toward the better-ranked chunk.
                scored.append((overlap + hit.score, position, sentence))
        scored.sort(key=lambda item: item[0], reverse=True)

        picked: list[tuple[int, str]] = []
        seen: set[str] = set()
        for score, position, sentence in scored:
            if score <= 0 or sentence in seen:
                continue
            seen.add(sentence)
            picked.append((position, sentence))
            if len(picked) >= self.max_sentences:
                break
        if not picked:
            return "The retrieved passages do not contain an answer to that question."
        return " ".join(f"{sentence} [{position}]" for position, sentence in picked)


class OpenAICompatibleLLM:
    """Chat completions via an OpenAI-compatible HTTP API (stdlib only)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.name = f"openai-compatible:{model}"

    def answer(self, question: str, hits: list[SearchHit]) -> str:
        passages = "\n\n".join(
            f"[{position}] ({hit.chunk.citation_label})\n{hit.chunk.text}"
            for position, hit in enumerate(hits, start=1)
        )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Passages:\n\n{passages}\n\nQuestion: {question}",
                    },
                ],
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError("LLM returned an empty answer")
        return text


def get_answer_provider(env: dict[str, str] | None = None) -> AnswerProvider:
    """Real LLM when OPENAI_API_KEY is set, extractive mock otherwise."""
    env = os.environ if env is None else env
    api_key = env.get("OPENAI_API_KEY", "").strip()
    if api_key:
        return OpenAICompatibleLLM(
            api_key=api_key,
            base_url=env.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=env.get("OPENAI_MODEL", "gpt-4o-mini"),
        )
    return MockLLM()
