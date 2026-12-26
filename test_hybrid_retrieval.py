"""Offline BM25, fusion and RAG orchestration regression tests."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from chunking import chunk_document
from document_loader import load_document
from embeddings import EmbeddingResult
from hybrid_retrieval import reciprocal_rank_fusion, retrieve_mode
from rag import INSUFFICIENT, answer_question
from retrieval import Hit, SearchResult
from sparse_retrieval import retrieve_sparse, tokenize
from test_embeddings import fake_model
from vector_store import PREFIX, database_path, list_indexes, open_store, save_chunks
import test_vector_store


def record(key, text, filename="notes.txt", chunk=1):
    metadata = {"filename": filename, "chunk_id": chunk, "source_sha256": filename,
                "start_word": 1, "end_word": len(text.split())}
    return key, text, json.dumps(metadata, sort_keys=True)


def hit(key, text, similarity=0.0, bm25=None):
    return Hit(key, 1, "notes.txt", None, text, similarity, {}, bm25)


class SparseRetrievalTests(unittest.TestCase):
    def test_tokenization_and_exact_identifier(self):
        self.assertEqual(tokenize("ERR_50281, HTTP-Server's status!"),
                         ["err_50281", "http", "server", "s", "status"])
        corpus = (record("a", "A generic error occurred."),
                  record("b", "Failure (ERR_50281): retry the request.", "errors.pdf", 3))
        with patch("sparse_retrieval._corpus", return_value=(corpus, 0)):
            result = retrieve_sparse("err_50281?", 5)
        self.assertEqual([row.record_id for row in result.hits], ["b"])
        self.assertEqual(result.hits[0].text, corpus[1][1])
        self.assertEqual(result.hits[0].metadata["source_sha256"], "errors.pdf")
        self.assertEqual(result.hits[0].chunk_id, 3)
        self.assertIsInstance(result.hits[0].bm25_score, float)

    def test_bm25_ranking_empty_inputs_and_corpus_change(self):
        first = (record("a", "river river mountain"), record("b", "river coast"),
                 record("c", "plain"), record("d", "forest"), record("e", "lake"))
        second = (record("a", "desert desert mountain"), record("b", "desert coast"),
                  record("c", "plain"), record("d", "forest"), record("e", "lake"))
        with patch("sparse_retrieval._corpus", return_value=(first, 0)) as source:
            self.assertEqual([row.record_id for row in retrieve_sparse("river", 2).hits],
                             ["a", "b"])
            self.assertEqual(retrieve_sparse("unknown", 2).hits, [])
            source.return_value = (second, 0)
            self.assertEqual(retrieve_sparse("river", 2).hits, [])
            self.assertEqual([row.record_id for row in retrieve_sparse("desert", 2).hits],
                             ["a", "b"])
        with patch("sparse_retrieval._corpus") as source:
            self.assertEqual(retrieve_sparse("!?", 2).hits, [])
            source.assert_not_called()
            source.return_value = ((), 0)
            self.assertEqual(retrieve_sparse("anything", 2).hits, [])

    def test_persisted_corpus_updates_invalidate_index_without_embedding(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict(os.environ,
                                     AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma")))
        chunks = chunk_document(load_document("errors.txt", b"ERR_50281 original"), 2, 0)
        save_chunks(chunks, EmbeddingResult(np.array([[1., 0.]], dtype=np.float32), 256, 0),
                    "content-digest", 2, 0)
        first = retrieve_sparse("ERR_50281", 5)
        self.assertEqual(len(first.hits), 1)
        self.assertEqual(first.hits[0].text, "ERR_50281 original")
        version = list_indexes()[0]["version"]
        with open_store(database_path()) as client:
            collection = client.get_collection(PREFIX + version, embedding_function=None)
            collection.update(ids=[first.hits[0].record_id], documents=["ERR_7 changed"],
                              embeddings=[[1., 0.]])
        self.assertEqual(retrieve_sparse("ERR_50281", 5).hits, [])
        updated = retrieve_sparse("ERR_7", 5)
        self.assertEqual(updated.hits[0].record_id, first.hits[0].record_id)
        self.assertEqual(updated.hits[0].text, "ERR_7 changed")
        self.assertEqual(updated.hits[0].metadata["source_sha256"], "content-digest")

        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        model = fake_model()
        model.max_seq_length = 256
        with patch("embeddings.load_embedding_model", return_value=model):
            app = AppTest.from_file(str(page), default_timeout=30).run()
            app.selectbox[0].set_value("sparse")
            app.text_input[0].set_value("ERR_7")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.text, ([item.value for item in app.info],
                                       [item.value for item in app.error]))
            self.assertIn("BM25", app.text[0].value)
            app.selectbox[0].set_value("hybrid")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertIn("RRF", app.text[0].value)


class FusionTests(unittest.TestCase):
    def test_rrf_scores_deduplication_single_branch_and_ties(self):
        dense = [hit("a", "alpha", .8), hit("b", "beta", .6)]
        sparse = [hit("b", "beta", bm25=2.5), hit("c", "charlie", bm25=1.1)]
        result = reciprocal_rank_fusion(dense, sparse, k=60)
        self.assertEqual([row.record_id for row in result], ["b", "a", "c"])
        self.assertAlmostEqual(result[0].rrf_score, 1 / 61 + 1 / 62)
        self.assertEqual((result[0].dense_rank, result[0].sparse_rank), (2, 1))
        self.assertEqual((result[0].similarity, result[0].bm25_score), (.6, 2.5))
        self.assertIsNone(result[1].sparse_rank)
        self.assertIsNone(result[2].dense_rank)
        self.assertEqual([row.record_id for row in reciprocal_rank_fusion(
            [hit("z", "z"), hit("a", "a")], [hit("a", "a"), hit("z", "z")])], ["a", "z"])
        self.assertEqual(len(reciprocal_rank_fusion(dense, sparse, limit=1)), 1)
        self.assertEqual(reciprocal_rank_fusion([], []), [])
        self.assertEqual([row.record_id for row in reciprocal_rank_fusion([], sparse)],
                         ["b", "c"])

    def test_modes_and_no_unneeded_dense_embedding(self):
        dense = SearchResult([hit("d", "dense", .8)], .1, 0)
        sparse = SearchResult([hit("s", "sparse", bm25=2)], .1, 0, "sparse")
        with patch("retrieval.retrieve", return_value=dense) as dense_search, \
             patch("hybrid_retrieval.retrieve_sparse", return_value=sparse) as sparse_search:
            self.assertEqual(retrieve_mode("query").mode, "dense")
            dense_search.assert_called_once()
            sparse_search.assert_not_called()
            self.assertEqual(retrieve_mode("query", "sparse").hits, sparse.hits)
            self.assertEqual(dense_search.call_count, 1)
            mixed = retrieve_mode("query", "hybrid", dense_k=2, sparse_k=3)
            self.assertEqual({row.record_id for row in mixed.hits}, {"d", "s"})
            self.assertEqual(mixed.mode, "hybrid")


class RagModeTests(unittest.TestCase):
    def test_sparse_and_hybrid_abstain_without_groq(self):
        with patch("rag.retrieve_mode", return_value=SearchResult([], 0, 0, "sparse")), \
             patch("rag.generate_response") as generate:
            _, prepared, answer = answer_question("missing", mode="sparse")
            self.assertFalse(prepared.sources)
            self.assertEqual(answer.text, INSUFFICIENT)
            generate.assert_not_called()
        with patch("rag.retrieve_mode", return_value=SearchResult([], 0, 0, "hybrid")), \
             patch("rag.generate_response") as generate:
            self.assertEqual(answer_question("missing", mode="hybrid")[2].text, INSUFFICIENT)
            generate.assert_not_called()

    def test_reranking_precedes_selection_and_sparse_ignores_cosine_cutoff(self):
        candidates = [hit("a", "first", bm25=3), hit("b", "second", bm25=2)]
        result = SearchResult(candidates, 0, 0, "sparse")
        cross_encoder = Mock()
        cross_encoder.predict.return_value = [0.1, 0.9]
        response = Mock(answer="The second item [S1].")
        with patch("rag.retrieve_mode", return_value=result), \
             patch("rag.generate_response", return_value=response) as generate:
            search, prepared, answer = answer_question(
                "which?", top_k=1, threshold=.99, mode="sparse", sparse_k=2,
                reranking=True, reranker_loader=lambda: cross_encoder)
        self.assertEqual([row.record_id for row in search.hits], ["b"])
        self.assertEqual(prepared.sources["S1"].record_id, "b")
        self.assertEqual(answer.citations, ("S1",))
        generate.assert_called_once()
        cross_encoder.predict.assert_called_once()
