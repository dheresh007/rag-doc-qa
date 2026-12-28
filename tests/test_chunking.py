import unittest

from rag_doc_qa.chunking import chunk_document
from rag_doc_qa.documents import Document


def doc(text: str) -> Document:
    return Document(source="test.md", path="test.md", text=text)


class ChunkingTests(unittest.TestCase):
    def test_heading_tracked_and_starts_new_chunk(self):
        chunks = chunk_document(doc("# Title\n\nIntro paragraph.\n\n## Remote work\n\nThree days a week."))
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].heading, "Remote work")
        self.assertEqual(chunks[1].citation_label, "test.md > Remote work")
        self.assertNotIn("Remote work", chunks[1].text)

    def test_chunk_ids_are_stable_and_sequential(self):
        chunks = chunk_document(doc("One.\n\n## A\n\nTwo.\n\n## B\n\nThree."))
        self.assertEqual([c.chunk_id for c in chunks], ["test.md#0", "test.md#1", "test.md#2"])

    def test_long_paragraph_split_on_sentences_with_overlap(self):
        paragraph = " ".join(f"Sentence number {i} explains the policy in detail." for i in range(40))
        chunks = chunk_document(doc(paragraph), max_chars=300, overlap_chars=80)
        self.assertGreater(len(chunks), 2)
        # Overlap: the end of one chunk reappears at the start of the next.
        tail_words = chunks[0].text.split()[-4:]
        self.assertTrue(any(word in chunks[1].text for word in tail_words))

    def test_unbroken_line_hard_split(self):
        chunks = chunk_document(doc("x" * 1000), max_chars=300, overlap_chars=0)
        self.assertTrue(all(len(c.text) <= 300 for c in chunks))
        self.assertEqual(sum(len(c.text) for c in chunks), 1000)

    def test_empty_document_produces_no_chunks(self):
        self.assertEqual(chunk_document(doc("\n\n  \n")), [])

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(doc("text"), max_chars=100, overlap_chars=100)


if __name__ == "__main__":
    unittest.main()
