"""Run semantic searches against real, isolated persistent Chroma collections."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from embeddings import MODEL_NAME, MODEL_REVISION
from retrieval import retrieve
from test_embeddings import fake_model
import test_vector_store
from vector_store import PREFIX, VectorStoreError, database_path, list_indexes, open_store


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma")))
        self.model = fake_model()
        self.model.encode.side_effect = lambda texts, **kwargs: np.array([[1., 0.]], dtype=np.float32)
        self.loader = Mock(return_value=self.model)

    def seed(self, version, vectors, metric="cosine", **overrides):
        metadata = dict(filename=version + ".pdf", model=MODEL_NAME, model_revision=MODEL_REVISION,
                        dimensions=2, expected_chunks=len(vectors), chunk_size=10, overlap=0)
        metadata.update(overrides)
        with open_store(database_path()) as client:
            collection = client.create_collection(PREFIX + version, metadata=metadata,
                                                  configuration={"hnsw": {"space": metric}},
                                                  embedding_function=None)
            if vectors:
                collection.add(ids=[f"{version}-{i}" for i in range(len(vectors))], embeddings=vectors,
                               documents=[f"Text {version} {i}" for i in range(len(vectors))],
                               metadatas=[dict(metadata, chunk_id=i+1, page_number=i+2)
                                          for i in range(len(vectors))])

    def search(self, k=5):
        return retrieve("ask", k, model_loader=self.loader)

    def test_global_ranking_scores_metadata_and_one_query_embedding(self):
        self.seed("first", [[-1., 0.], [1., 0.]])
        self.seed("second", [[0.6, 0.8]])
        result = self.search(2)
        self.assertEqual([h.record_id for h in result.hits], ["first-1", "second-0"])
        np.testing.assert_allclose([h.similarity for h in result.hits], [1., 0.6], atol=1e-6)
        hit = result.hits[0]
        self.assertEqual((hit.chunk_id, hit.filename, hit.page_number, hit.text),
                         (2, "first.pdf", 3, "Text first 1"))
        self.model.encode.assert_called_once()
        self.assertEqual(self.model.encode.call_args.args[0], ["ask"])
        self.assertGreaterEqual(result.elapsed_seconds, 0)
        self.assertAlmostEqual(self.search(100).hits[-1].similarity, -1.)

    def test_empty_incompatible_incomplete_and_oversized_inputs(self):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            retrieve("  ", 2, model_loader=self.loader)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            self.search(0)
        self.assertFalse(self.search().hits)
        self.assertFalse(database_path().exists())
        self.seed("empty", [])
        self.seed("wrong-model", [[1., 0.]], model="other")
        self.seed("wrong-revision", [[1., 0.]], model_revision="other")
        self.seed("unfinished", [[1., 0.]], expected_chunks=2)
        self.assertFalse(self.search().hits)
        self.loader.assert_not_called()
        self.seed("wrong-width", [[1., 0., 0.]], dimensions=3)
        result = self.search()
        self.assertEqual(result.skipped_versions, 4)
        self.assertFalse(result.hits)
        self.model.encode.assert_not_called()
        self.seed("good", [[1., 0.]])
        with self.assertRaisesRegex(VectorStoreError, "Shorten the question"):
            retrieve("oversized question", 2, model_loader=self.loader)
        self.model.encode.assert_not_called()

    def test_non_cosine_indexes_are_copied_without_changing_sources(self):
        for metric in ["ip", "l2"]:
            self.seed(metric, [[0., 1.], [5., 0.]], metric)
        for _ in range(2):
            result = self.search()
            self.assertEqual(len(result.hits), 4)
            np.testing.assert_allclose([h.similarity for h in result.hits], [1., 1., 0., 0.], atol=1e-6)
        self.assertEqual(len(list_indexes()), 2)
        with open_store(database_path()) as client:
            self.assertEqual(len(client.list_collections()), 4)
            for metric in ["ip", "l2"]:
                original = client.get_collection(PREFIX + metric, embedding_function=None)
                copy = client.get_collection("ai-lab-cosine-" + str(original.id), embedding_function=None)
                self.assertEqual(original.configuration["hnsw"]["space"], metric)
                self.assertEqual(copy.configuration["hnsw"]["space"], "cosine")
                for collection in [original, copy]:
                    rows = collection.get(include=["documents", "embeddings", "metadatas"])
                    i = rows["ids"].index(metric + "-1")
                    self.assertEqual(rows["documents"][i], "Text " + metric + " 1")
                    self.assertEqual(rows["metadatas"][i]["chunk_id"], 2)
                    np.testing.assert_array_equal(rows["embeddings"][i], [5., 0.])
        self.assertEqual(self.model.encode.call_count, 2)

    def test_page_search_without_upload(self):
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        with patch("embeddings.load_embedding_model", return_value=self.model):
            app = AppTest.from_file(str(page), default_timeout=30).run()
            self.assertTrue(app.button[0].disabled)
            self.seed("demo", [[1., 0.], [0., 1.]])
            app.run()
            app.button[0].click().run()
            self.assertIn("Enter a question", app.info[-1].value)
            app.number_input[0].set_value(1)
            app.text_input[0].set_value("ask")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.code), 1)
            self.assertIn("Rank 1", app.text[0].value)
            self.assertIn("demo.pdf", app.text[0].value)
            self.assertIn("Retrieval time", app.caption[-1].value)

    def test_unexpected_copy_is_preserved_and_never_queried(self):
        self.seed("legacy", [[1., 0.]], "l2")
        with open_store(database_path()) as client:
            source = client.get_collection(PREFIX + "legacy", embedding_function=None)
            client.create_collection("ai-lab-cosine-" + str(source.id),
                                     metadata={"source_id": "unrelated"}, embedding_function=None)
        with self.assertRaisesRegex(VectorStoreError, "unexpected settings or source identity"):
            self.search()
        with open_store(database_path()) as client:
            self.assertEqual(sorted(c.count() for c in client.list_collections()), [0, 1])
