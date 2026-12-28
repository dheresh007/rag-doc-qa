import json
import math
import unittest
from unittest.mock import patch

from rag_doc_qa.embeddings import HashingEmbedder, OpenAICompatibleEmbedder, get_embedder


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


class HashingEmbedderTests(unittest.TestCase):
    def test_deterministic_and_normalized(self):
        embedder = HashingEmbedder(dimension=128)
        first, second = embedder.embed(["remote work policy", "remote work policy"])
        self.assertEqual(first, second)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in first)), 1.0, places=6)

    def test_related_text_scores_higher_than_unrelated(self):
        embedder = HashingEmbedder()
        query, related, unrelated = embedder.embed(
            [
                "how many remote work days",
                "employees may work remotely three days per week",
                "the quarterly revenue report lists regional sales totals",
            ]
        )
        self.assertGreater(cosine(query, related), cosine(query, unrelated))

    def test_empty_text_is_zero_vector(self):
        vector = HashingEmbedder(dimension=16).embed([""])[0]
        self.assertEqual(vector, [0.0] * 16)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class OpenAIEmbedderTests(unittest.TestCase):
    def test_response_items_reordered_by_index(self):
        payload = {
            "data": [
                {"index": 1, "embedding": [0.0, 2.0]},
                {"index": 0, "embedding": [3.0, 0.0]},
            ]
        }
        embedder = OpenAICompatibleEmbedder(api_key="test-key")
        with patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
            vectors = embedder.embed(["first", "second"])
        self.assertEqual(vectors[0], [1.0, 0.0])  # normalized
        self.assertEqual(vectors[1], [0.0, 1.0])
        self.assertEqual(embedder.dimension, 2)

    def test_get_embedder_selects_by_env(self):
        self.assertIsInstance(get_embedder({}), HashingEmbedder)
        real = get_embedder({"OPENAI_API_KEY": "k", "OPENAI_EMBEDDING_MODEL": "m1"})
        self.assertIsInstance(real, OpenAICompatibleEmbedder)
        self.assertEqual(real.model, "m1")


if __name__ == "__main__":
    unittest.main()
