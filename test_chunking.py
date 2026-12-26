"""Offline tests for word windows and the interactive chunk preview."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from chunking import chunk_document
from document_loader import DocumentPage, LoadedDocument, load_document


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.document = load_document("notes.txt", "one\ttwo\n三  four\u00a0five".encode())

    def test_window_boundaries(self):
        for size, overlap, spans in [
            (3, 1, [(1, 3), (3, 5)]),
            (4, 2, [(1, 4), (3, 5)]),
            (3, 0, [(1, 3), (4, 5)]),
            (3, 2, [(1, 3), (2, 4), (3, 5)]),
            (5, 4, [(1, 5)]),
            (9, 8, [(1, 5)]),
            (1, 0, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5)]),
        ]:
            with self.subTest(size=size, overlap=overlap):
                chunks = chunk_document(self.document, size, overlap)
                self.assertEqual([(c.start_word, c.end_word) for c in chunks], spans)
                for i, chunk in enumerate(chunks, 1):
                    self.assertEqual((chunk.filename, chunk.page_number, chunk.chunk_id),
                                     ("notes.txt", None, i))
                    start, end = spans[i - 1]
                    self.assertEqual(chunk.text, " ".join(self.document.text.split()[start - 1:end]))
                    self.assertEqual(chunk.word_count, end - start + 1)

    def test_pdf_pages_are_independent(self):
        pages = (DocumentPage(1, "a b c"), DocumentPage(2, ""), DocumentPage(3, "a b"))
        document = LoadedDocument("notes.pdf", 100, "a b c\na b", pages)
        chunks = chunk_document(document, 2, 1)
        self.assertEqual([(c.chunk_id, c.page_number, c.start_word, c.end_word, c.text)
                          for c in chunks],
                         [(1, 1, 1, 2, "a b"), (2, 1, 2, 3, "b c"), (3, 3, 1, 2, "a b")])

    def test_no_words(self):
        for document in [LoadedDocument("empty.txt", 0, ""), load_document("blank.txt", b" \n\t"),
                         LoadedDocument("blank.pdf", 100, "", (DocumentPage(1, ""),))]:
            self.assertEqual(chunk_document(document, 10, 9), [])

    def test_invalid_settings(self):
        for size, overlap in [(0, 0), (-1, 0), (3, -1), (3, 3), (3, 4), (1.5, 0), (2, True)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValueError):
                chunk_document(self.document, size, overlap)

    def test_interactive_settings_and_preview(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder) / "chroma")))
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        app = AppTest.from_file(str(page)).run()
        app.file_uploader[0].set_value(("demo.txt", b"a b c d e", "text/plain")).run()
        app.number_input[0].set_value(3).run()
        app.number_input[1].set_value(1).run()
        self.assertEqual([m.value for m in app.metric[-2:]], ["2", "2"])
        app.number_input[2].set_value(2).run()
        self.assertEqual(app.code[-1].value, "c d e")
        self.assertIn("Words 3–5 | 3 words", app.text[-1].value)
        app.number_input[0].set_value(1).run()
        self.assertEqual(app.number_input[1].value, 0)
        self.assertEqual(app.metric[-2].value, "5")
        app.file_uploader[0].set_value(("blank.txt", b"  ", "text/plain")).run()
        self.assertEqual(app.metric[-2].value, "0")
        self.assertFalse(app.code)
        self.assertFalse(app.exception)
