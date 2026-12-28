import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_doc_qa.embeddings import HashingEmbedder
from rag_doc_qa.llm import MockLLM, OpenAICompatibleLLM
from rag_doc_qa.rag import RagPipeline

SAMPLE_DOC = """# Handbook

## Remote work

Employees may work remotely up to three days per week. Everyone is expected
in the office on Tuesdays for team planning.

## Expenses

Expense reports must be submitted within thirty days of the purchase date.
Receipts are required for any single expense over twenty-five dollars.
"""


class ExplodingEmbedder:
    name = "exploding"
    dimension = 8

    def embed(self, texts):
        raise ConnectionError("embeddings API down")


class ExplodingLLM:
    name = "exploding-llm"

    def answer(self, question, hits):
        raise ConnectionError("chat API down")


class RagPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name)
        (self.docs / "handbook.md").write_text(SAMPLE_DOC, encoding="utf-8")
        self.pipeline = RagPipeline(embedder=HashingEmbedder(), answer_provider=MockLLM())
        self.pipeline.index(str(self.docs))

    def tearDown(self):
        self.tmp.cleanup()

    def test_answer_is_grounded_and_cited(self):
        answer = self.pipeline.ask("How many days per week can employees work remotely?")
        self.assertFalse(answer.refused)
        self.assertIn("three days per week", answer.text)
        self.assertIn("[1]", answer.text)
        self.assertEqual(answer.citations[0].chunk.heading, "Remote work")

    def test_off_topic_question_is_refused(self):
        answer = self.pipeline.ask("What is the capital of France?")
        self.assertTrue(answer.refused)
        self.assertEqual(answer.citations, [])

    def test_embedder_failure_at_index_time_falls_back_offline(self):
        pipeline = RagPipeline(embedder=ExplodingEmbedder(), answer_provider=MockLLM())
        result = pipeline.index(str(self.docs))
        self.assertTrue(result.fell_back)
        self.assertEqual(result.embedder_name, "hashing-offline")
        self.assertFalse(pipeline.ask("expense report deadline days").refused)

    def test_query_embedding_failure_degrades_to_keyword_search(self):
        # Index built offline, then the query embedder breaks.
        self.pipeline.embedder = ExplodingEmbedder()
        answer = self.pipeline.ask("How many remote days per week?")
        self.assertEqual(answer.retrieval_mode, "lexical-fallback")
        self.assertFalse(answer.refused)
        self.assertIn("three days", answer.text)

    def test_llm_failure_falls_back_to_extractive_answer(self):
        self.pipeline.answer_provider = ExplodingLLM()
        answer = self.pipeline.ask("What is the expense report deadline in days?")
        self.assertEqual(answer.answer_provider, "exploding-llm->mock-fallback")
        self.assertIn("thirty days", answer.text)

    def test_ask_before_index_raises(self):
        with self.assertRaises(ValueError):
            RagPipeline(embedder=HashingEmbedder(), answer_provider=MockLLM()).ask("anything?")

    def test_saved_index_can_be_reloaded_and_queried(self):
        from rag_doc_qa.store import VectorStore

        path = self.docs / "index.json"
        self.pipeline.store.save(path)
        pipeline = RagPipeline(embedder=HashingEmbedder(), answer_provider=MockLLM())
        pipeline.store = VectorStore.load(path)
        self.assertIn("three days", pipeline.ask("remote work days per week").text)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class OpenAILLMTests(unittest.TestCase):
    def test_answer_parsed_from_chat_response(self):
        payload = {"choices": [{"message": {"content": "Three days per week. [1]"}}]}
        llm = OpenAICompatibleLLM(api_key="test-key")
        pipeline = RagPipeline(embedder=HashingEmbedder(), answer_provider=llm)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "handbook.md").write_text(SAMPLE_DOC, encoding="utf-8")
            pipeline.index(tmp)
            with patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
                answer = pipeline.ask("How many remote days per week?")
        self.assertEqual(answer.text, "Three days per week. [1]")
        self.assertTrue(answer.answer_provider.startswith("openai-compatible:"))


if __name__ == "__main__":
    unittest.main()
