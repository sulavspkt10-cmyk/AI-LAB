"""Known retrieval scores and an offline round trip through Streamlit, Chroma and SQLite."""

from pathlib import Path
import tempfile
import unittest
from uuid import uuid4
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from database import get_rag_benchmark_results, list_rag_benchmarks, save_rag_benchmark
from embeddings import MODEL_NAME, MODEL_REVISION
from rag_evaluation import load_fixture, run_benchmark, run_comparison, score_ranking, summarize
from retrieval import retrieve
from test_embeddings import fake_model
import test_vector_store
from vector_store import PREFIX, database_path, list_indexes, open_store


class ScoringTests(unittest.TestCase):
    def test_short_ranking_and_cutoff(self):
        scores = score_ranking(["miss", "a"], ["a", "b"], 4)
        self.assertEqual(scores, dict(precision=0.25, recall=0.5, reciprocal_rank=0.5,
                                      unsupported_candidates=None))
        self.assertEqual(score_ranking(["miss", "a"], ["a"], 1)["recall"], 0)
        self.assertEqual(score_ranking([], ["a"], 4)["reciprocal_rank"], 0)

    def test_unanswerable_questions_scored_separately(self):
        rankings = [(["a"], ["a"]), ([], ["b"]), ([], []), (["miss"], [])]
        rows = [dict(score_ranking(ids, labels, 2), latency_ms=i) for i, (ids, labels) in enumerate(rankings)]
        self.assertIsNone(rows[2]["recall"])
        self.assertEqual([r["unsupported_candidates"] for r in rows[2:]], [0, 1])
        self.assertEqual(summarize(rows), dict(precision=0.25, recall=0.5, mrr=0.5,
                                               unsupported_rate=0.5, mean_latency_ms=1.5))

    def test_fixture_labels(self):
        passages, questions = load_fixture()
        self.assertGreaterEqual(len(questions), 10)
        self.assertEqual(len(questions), len({q["id"] for q in questions}))
        for q in questions:
            self.assertTrue(set(q["relevant_passages"]).issubset(passages))
            self.assertEqual(bool(q["expected_answer"]), bool(q["relevant_passages"]))

    def test_page_comparison_and_collection_isolation(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        root = Path(folder.name)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(root / "vectors"),
                                     AI_LAB_DB_PATH=str(root / "history.db")))
        model = fake_model()
        model.max_seq_length = 512
        with open_store(database_path()) as client:
            metadata = dict(filename="user.txt", model=MODEL_NAME, model_revision=MODEL_REVISION,
                            dimensions=2, expected_chunks=1, chunk_id=1)
            user = client.create_collection(PREFIX + "user", metadata=metadata,
                                            configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
            user.add(ids=["private"], documents=["private"], embeddings=[[1., 0.]], metadatas=[metadata])
        first = run_benchmark(10, -1, model_loader=lambda: model)
        save_rag_benchmark(first)
        save_rag_benchmark(first)
        self.assertEqual(len(list_rag_benchmarks()), 1)
        rows = get_rag_benchmark_results(first["id"])
        self.assertEqual(rows, first["results"])
        passages, _ = load_fixture()
        for row in rows:
            self.assertEqual({h["record_id"] for h in row["hits"]}, set(passages))
        self.assertEqual(first["summary"]["recall"], 1)
        self.assertEqual(first["summary"]["unsupported_rate"], 1)
        self.assertEqual(first["config"]["metric_version"], 3)
        self.assertEqual(len(rows[0]["end_to_end_latency_samples_ms"]), 1)
        self.assertGreaterEqual(first["summary"]["mean_end_to_end_latency_ms"], 0)
        self.assertAlmostEqual(first["summary"]["estimated_combined_latency_ms"],
                               first["summary"]["mean_latency_ms"] +
                               first["summary"]["mean_reranking_ms"])
        self.assertEqual(len(list_indexes()), 1)
        user_hits = retrieve("ask", 10, model_loader=lambda: model).hits
        self.assertEqual([h.record_id for h in user_hits], ["private"])
        with open_store(database_path()) as client:
            self.assertEqual(client.get_collection(PREFIX + "user").get()["documents"], ["private"])

        cross_encoder = Mock()
        cross_encoder.predict.side_effect = lambda pairs, **kwargs: list(range(len(pairs)))
        reranked = run_benchmark(3, -1, candidate_k=8, reranking=True,
                                model_loader=lambda: model, reranker_loader=lambda: cross_encoder)
        baseline = run_benchmark(3, -1, candidate_k=8, model_loader=lambda: model)
        self.assertEqual(reranked["results"][0]["candidates"], baseline["results"][0]["candidates"])
        self.assertEqual(reranked["results"][0]["hits"],
                         list(reversed(baseline["results"][0]["candidates"]))[:3])
        self.assertTrue(reranked["config"]["reranker_revision"])
        save_rag_benchmark(reranked)
        self.assertEqual(get_rag_benchmark_results(reranked["id"]), reranked["results"])
        baseline_pair, reranked_pair = run_comparison(
            3, -1, candidate_k=8, repetitions=2, model_loader=lambda: model,
            reranker_loader=lambda: cross_encoder)
        self.assertEqual(baseline_pair["config"]["repetitions"], 2)
        self.assertEqual(reranked_pair["config"]["repetitions"], 2)
        for baseline_row, reranked_row in zip(baseline_pair["results"], reranked_pair["results"]):
            self.assertEqual(baseline_row["candidates"], reranked_row["candidates"])
            self.assertEqual(baseline_row["retrieval_latency_samples_ms"],
                             reranked_row["retrieval_latency_samples_ms"])
            for row in (baseline_row, reranked_row):
                self.assertEqual(len(row["retrieval_latency_samples_ms"]), 2)
                self.assertEqual(len(row["reranking_latency_samples_ms"]), 2)
                self.assertEqual(len(row["end_to_end_latency_samples_ms"]), 2)
                self.assertAlmostEqual(row["end_to_end_latency_ms"],
                                       sum(row["end_to_end_latency_samples_ms"]) / 2)

        historical = dict(first, id=str(uuid4()), summary=dict(first["summary"]),
                          results=[dict(row) for row in first["results"]])
        historical["summary"].pop("mean_end_to_end_latency_ms")
        historical["summary"].pop("estimated_combined_latency_ms")
        for category in historical["summary"]["by_category"].values():
            category.pop("mean_end_to_end_latency_ms")
            category.pop("estimated_combined_latency_ms")
        for row in historical["results"]:
            row.pop("end_to_end_latency_ms")
            row.pop("end_to_end_latency_samples_ms")
        save_rag_benchmark(historical)
        saved_historical = next(run for run in list_rag_benchmarks() if run["id"] == historical["id"])
        self.assertNotIn("mean_end_to_end_latency_ms", saved_historical["summary"])
        self.assertNotIn("end_to_end_latency_ms", get_rag_benchmark_results(historical["id"])[0])

        page = Path(__file__).parent / "lab_pages" / "rag_benchmarking.py"
        with patch("rag_evaluation.run_benchmark",
                   side_effect=lambda k, t, **kwargs: run_benchmark(k, t, model_loader=lambda: model, **kwargs)):
            app = AppTest.from_file(str(page), default_timeout=30).run()
            app.slider[0].set_value(1.0)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), 4)
            self.assertIn("Mean end-to-end retrieval latency (ms)", app.dataframe[0].value)
            self.assertEqual(app.dataframe[0].value[
                "Mean end-to-end retrieval latency (ms)"].isna().sum(), 1)
            latest = list_rag_benchmarks()[0]
            self.assertEqual(latest["config"]["threshold"], 1)
            self.assertLess(latest["summary"]["recall"], first["summary"]["recall"])
            next(box for box in app.selectbox if box.label == "Inspect a run").set_value(first["id"]).run()
            self.assertFalse(app.exception)
            self.assertTrue(all(app.dataframe[1].value["Returned"] == len(passages)))
