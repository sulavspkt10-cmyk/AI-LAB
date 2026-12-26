"""Fixture integrity, known metrics and shared-pool integration tests."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from benchmark_datasets import load_dataset, validate_dataset, _unique_object
from database import save_rag_benchmark, list_rag_benchmarks, get_rag_benchmark_results
from rag_evaluation import evaluate_hits, extended_summary, run_benchmark, run_comparison
from reranker import Ranking
from retrieval import Hit, retrieve
from test_embeddings import fake_model
import test_vector_store
from vector_store import database_path, open_store, list_indexes


class DatasetTests(unittest.TestCase):
    def test_schema_and_ground_truth(self):
        passages, questions = load_dataset("hard_negative")
        self.assertEqual(len(questions), 40)
        self.assertEqual(sum(q["answerable"] for q in questions), 30)
        self.assertEqual(len({q["id"] for q in questions}), 40)
        self.assertTrue(any(len(q["relevant_passages"]) > 1 for q in questions))
        self.assertTrue(all(len(text.split()) <= 64 for text in passages.values()))
        self.assertEqual(len(load_dataset()[1]), 12)

    def test_reject_bad_labels_and_schema(self):
        passages, questions = load_dataset("hard_negative")
        changes = [dict(relevant_passages=["missing"]), dict(hard_negative_passages=["ug25"]),
                   dict(evidence={"ug25": "invented support"}), dict(answerable=False),
                   dict(expected_answer=None), dict(difficulty="unknown"), dict(question=42),
                   dict(hard_negative_passages=["ug24", "ug24"])]
        for change in changes:
            with self.subTest(change=change):
                rows = deepcopy(questions)
                rows[0].update(change)
                with self.assertRaises(ValueError):
                    validate_dataset(passages, rows)
        with self.assertRaises(ValueError):
            validate_dataset(passages, questions + [questions[0]])
        with self.assertRaises(ValueError):
            _unique_object([("p", "first"), ("p", "second")])

    def test_metrics_positions_and_undefined_categories(self):
        _, questions = load_dataset("hard_negative")
        q = dict(questions[26], relevant_passages=["a", "b"], hard_negative_passages=["n"])
        candidates = [Hit(k, i, "file", None, k, .8) for i, k in enumerate(["n", "a", "x"])]
        ranking = Ranking([candidates[0], candidates[1]], [], 0)
        row = evaluate_hits(q, candidates, ranking, 4, [2, 4], [0, 0], [5, 6])
        self.assertEqual((row["precision"], row["recall"], row["reciprocal_rank"]), (.25, .5, .5))
        self.assertEqual(row["candidate_recall"], .5)
        self.assertTrue(row["hard_negative_hit"])
        self.assertEqual(row["relevant_positions"]["a"], dict(original=2, reranked=None, final=2))
        self.assertEqual(row["relevant_positions"]["b"], dict(original=None, reranked=None, final=None))
        unanswerable = evaluate_hits(questions[-1], candidates, ranking, 4, [2], [0], [3])
        self.assertIsNone(unanswerable["recall"])
        self.assertIsNone(unanswerable["candidate_recall"])
        self.assertIsNone(unanswerable["hard_negative_hit"])
        self.assertEqual(extended_summary([unanswerable])["unsupported_rate"], 1)
        self.assertIsNone(extended_summary([unanswerable])["precision"])
        self.assertIsNone(extended_summary([row])["unsupported_rate"])
        self.assertIsNone(extended_summary([])["recall"])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma"),
                                    AI_LAB_DB_PATH=str(Path(folder.name) / "history.db")))
        self.model = fake_model()
        self.model.max_seq_length = 512
        self.cross = Mock()
        self.cross.predict.side_effect = lambda pairs, **kw: list(range(len(pairs)))

    def options(self):
        return dict(dataset="hard_negative", candidate_k=8, repetitions=2,
                    model_loader=lambda: self.model, reranker_loader=lambda: self.cross)

    def test_fair_comparison_reuse_persistence_and_isolation(self):
        original = run_benchmark(2, -1, model_loader=lambda: self.model)
        before = self.model.encode.call_count
        baseline, reranked = run_comparison(3, -1, **self.options())
        # One warm-up, two component searches and two complete searches per mode and question.
        # The first run also embeds 24 new passages in batches of sixteen.
        self.assertEqual(self.model.encode.call_count - before, 243)
        self.assertEqual(baseline["config"]["candidate_pool_hash"], reranked["config"]["candidate_pool_hash"])
        self.assertEqual(baseline["config"]["comparison_id"], reranked["config"]["comparison_id"])
        for a, b in zip(baseline["results"], reranked["results"]):
            self.assertEqual(a["candidates"], b["candidates"])
            self.assertEqual(a["retrieval_latency_samples_ms"], b["retrieval_latency_samples_ms"])
            self.assertEqual(len(b["reranking_latency_samples_ms"]), 2)
            self.assertEqual(a["hits"], a["candidates"][:3])
            self.assertEqual(b["hits"], list(reversed(b["candidates"]))[:3])
            for pos in b["relevant_positions"].values():
                if pos["original"] is not None:
                    self.assertEqual(pos["reranked"], 9 - pos["original"])
        for run in (original, baseline, reranked):
            save_rag_benchmark(run)
            save_rag_benchmark(run)
        self.assertEqual(len(list_rag_benchmarks()), 3)
        self.assertEqual(get_rag_benchmark_results(reranked["id"]), reranked["results"])
        with open_store(database_path()) as client:
            self.assertEqual(sorted(c.count() for c in client.list_collections()), [8, 24])
        self.assertEqual(list_indexes(), [])
        self.assertEqual(retrieve("ask", 3, model_loader=lambda: self.model).hits, [])
        before = self.model.encode.call_count
        run_benchmark(3, -1, **self.options())
        self.assertEqual(self.model.encode.call_count - before, 161)
        with open_store(database_path()) as client:
            self.assertEqual(sorted(c.count() for c in client.list_collections()), [8, 24])

    def test_threshold_filter_identical_and_empty_results(self):
        a, b = run_comparison(3, 1, **self.options())
        for left, right in zip(a["results"], b["results"]):
            self.assertEqual({h["record_id"] for h in left["hits"]},
                             {h["record_id"] for h in right["hits"]})
            self.assertEqual(left["hits"], [])
        self.assertEqual(a["summary"]["unsupported_rate"], 0)
        self.assertEqual(b["summary"]["hard_negative_rate"], 0)

    def test_page_dataset_selector_and_comparison(self):
        page = Path(__file__).parent / "lab_pages" / "rag_benchmarking.py"
        def compare(k, threshold, **kw):
            return run_comparison(k, threshold, model_loader=lambda: self.model,
                                  reranker_loader=lambda: self.cross, **kw)
        with patch("rag_evaluation.run_comparison", side_effect=compare):
            app = AppTest.from_file(str(page), default_timeout=30).run()
            app.radio[0].set_value("hard_negative")
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.dataframe[0].value), 2)
            self.assertEqual(len(app.dataframe[1].value), 40)
            self.assertEqual(len(list_rag_benchmarks()), 2)
