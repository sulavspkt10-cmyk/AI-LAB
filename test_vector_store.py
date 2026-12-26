"""Exercise the real persistent Chroma backend in isolated temporary directories."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from chunking import chunk_document
from document_loader import load_document
from embeddings import EmbeddingResult, generate_embeddings
from test_document_loader import make_pdf
from test_embeddings import fake_model
from vector_store import PREFIX, VectorStoreError, database_path, list_indexes, open_store, save_chunks


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.remove_store, folder)
        root = Path(folder.name)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(root / "chroma"),
                                    AI_LAB_DB_PATH=str(root / "history.db")))
        data = make_pdf("red blue", "", "green")
        self.digest = sha256(data).hexdigest()
        self.document = load_document("colors.pdf", data)
        self.chunks = chunk_document(self.document, 2, 0)
        self.result = EmbeddingResult(np.array([[0.6, 0.8], [1., 0.]], dtype=np.float32), 256, 0.1)

    @staticmethod
    def remove_store(folder):
        # Chroma's native workers can briefly retain file handles after client.close() on Windows.
        for attempt in range(20):
            try:
                folder.cleanup()
                return
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.1)

    def test_round_trip_versions_and_duplicates(self):
        self.assertEqual(list_indexes(), [])
        self.assertTrue(save_chunks(self.chunks, self.result, self.digest, 2, 0))
        self.assertFalse(save_chunks(self.chunks, self.result, self.digest, 2, 0))
        row, = list_indexes()
        with open_store(database_path()) as client:
            collection = client.get_collection(PREFIX + row["version"], embedding_function=None)
            self.assertEqual(collection.configuration["hnsw"]["space"], "cosine")
            data = collection.get(include=["documents", "metadatas", "embeddings"])
            for record_id, text, meta, vector in zip(data["ids"], data["documents"],
                                                      data["metadatas"], data["embeddings"], strict=True):
                index = meta["chunk_id"] - 1
                chunk = self.chunks[index]
                self.assertEqual(record_id, f"{row['version']}-{chunk.chunk_id}")
                self.assertEqual((text, meta["filename"], meta["page_number"], meta["start_word"],
                                  meta["end_word"]), (chunk.text, "colors.pdf", chunk.page_number,
                                                      chunk.start_word, chunk.end_word))
                self.assertEqual((meta["model"], meta["model_revision"], meta["chunk_size"],
                                  meta["overlap"]), (self.result.model_name, self.result.model_revision, 2, 0))
                np.testing.assert_allclose(vector, self.result.vectors[index])
        for size, overlap, digest, result in [
            (3, 0, self.digest, self.result), (2, 1, self.digest, self.result),
            (2, 0, "another-file-digest", self.result),
            (2, 0, self.digest, replace(self.result, model_revision="next")),
            (2, 0, self.digest, replace(self.result, model_name="other", vectors=np.ones((2, 3)))),
        ]:
            self.assertTrue(save_chunks(chunk_document(self.document, size, overlap),
                                        result, digest, size, overlap))
        self.assertEqual([r["stored_chunks"] for r in list_indexes()], [2] * 6)

    def test_partial_save_can_be_completed_and_invalid_rows_are_rejected(self):
        with self.assertRaises(VectorStoreError):
            save_chunks(self.chunks[:1], self.result, self.digest, 2, 0)
        self.assertEqual(list_indexes(), [])
        save_chunks(self.chunks, self.result, self.digest, 2, 0)
        row, = list_indexes()
        with open_store(database_path()) as client:
            collection = client.get_collection(PREFIX + row["version"], embedding_function=None)
            collection.delete(ids=[f"{row['version']}-2"])
        self.assertEqual(list_indexes()[0]["stored_chunks"], 1)
        self.assertTrue(save_chunks(self.chunks, self.result, self.digest, 2, 0))
        self.assertEqual(list_indexes()[0]["stored_chunks"], 2)

    def test_page_save_and_reopen_in_fresh_python_process(self):
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        model = fake_model()
        with (patch("embeddings.load_embedding_model", return_value=model),
              patch("embeddings.generate_embeddings", wraps=generate_embeddings) as generate):
            app = AppTest.from_file(str(page), default_timeout=30).run()
            app.file_uploader[0].set_value(("saved.txt", b"cat dog", "text/plain")).run()
            app.number_input[0].set_value(1).run()
            app.button[0].click().run()
            app.button[1].click().run()
            self.assertIn("version saved", app.success[0].value)
            app.button[1].click().run()
            self.assertIn("already saved", app.success[0].value)
            generate.assert_called_once()
            app.file_uploader[0].clear().run()
            self.assertEqual(app.dataframe[0].value["Filename"].tolist(), ["saved.txt"])
            self.assertFalse(app.exception)
        script = """
import sys
from streamlit.testing.v1 import AppTest
app = AppTest.from_file(sys.argv[1], default_timeout=45).run()
assert not app.exception and not app.file_uploader[0].value
assert app.dataframe[0].value['Stored chunks'].tolist() == [2]
assert app.dataframe[0].value['Filename'].tolist() == ['saved.txt']
"""
        check = subprocess.run([sys.executable, "-c", script, str(page)], capture_output=True,
                               text=True, timeout=60)
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_unavailable_database_keeps_upload_workflow_usable(self):
        database_path().write_text("A file cannot serve as a database directory.")
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        app = AppTest.from_file(str(page), default_timeout=30).run()
        self.assertIn("Database unavailable", app.error[0].value)
        app.file_uploader[0].set_value(("example.txt", b"some words", "text/plain")).run()
        self.assertEqual(app.code[0].value, "some words")
        self.assertFalse(app.exception)
