import tempfile
import unittest
from pathlib import Path

from rag_doc_qa.chunking import Chunk
from rag_doc_qa.store import VectorStore


def chunk(index: int, text: str) -> Chunk:
    return Chunk(chunk_id=f"doc.md#{index}", source="doc.md", heading="", index=index, text=text)


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.store = VectorStore()
        self.store.add(
            [chunk(0, "remote work three days"), chunk(1, "expense reports thirty days")],
            [[1.0, 0.0], [0.0, 1.0]],
            embedder_name="test-embedder",
        )

    def test_search_ranks_by_cosine(self):
        hits = self.store.search([0.9, 0.1], top_k=2)
        self.assertEqual(hits[0].chunk.index, 0)
        self.assertGreater(hits[0].score, hits[1].score)

    def test_mismatched_embedder_refused(self):
        with self.assertRaises(ValueError):
            self.store.add([chunk(2, "more")], [[1.0, 0.0]], embedder_name="other-embedder")

    def test_query_dimension_mismatch_refused(self):
        with self.assertRaises(ValueError):
            self.store.search([1.0, 0.0, 0.0])

    def test_lexical_search_scores_term_coverage(self):
        hits = self.store.lexical_search("remote work days")
        self.assertEqual(hits[0].chunk.index, 0)
        self.assertAlmostEqual(hits[0].score, 1.0)

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            self.store.save(path)
            loaded = VectorStore.load(path)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded.embedder_name, "test-embedder")
        self.assertEqual(loaded.search([0.0, 1.0])[0].chunk.index, 1)


if __name__ == "__main__":
    unittest.main()
