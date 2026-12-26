"""Offline comparative benchmark, migration and metric contracts."""

import os
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from benchmark_datasets import load_dataset
from comparative_benchmark import CONFIGURATIONS, _pool, _result, run_configurations, summarize_comparison
from database import (connect, get_rag_benchmark_results, list_rag_benchmarks,
                      save_rag_benchmark, save_rag_benchmarks)
from reranker import Ranking
from retrieval import Hit
from test_embeddings import fake_model
import test_vector_store


class ComparativeBenchmarkTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict(os.environ,
                                     AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma"),
                                     AI_LAB_DB_PATH=str(Path(folder.name) / "history.db")))
        self.model = fake_model()
        self.model.max_seq_length = 512
        self.cross = Mock()
        self.cross.predict.side_effect = lambda pairs, **kwargs: list(range(len(pairs)))

    def options(self, **overrides):
        options = dict(dataset="aldermere", top_k=3, dense_k=5, sparse_k=5,
                       fused_limit=7, threshold=-1, repetitions=2,
                       model_loader=lambda: self.model,
                       reranker_loader=lambda: self.cross)
        options.update(overrides)
        return options

    def test_six_configurations_shared_pools_timing_and_persistence(self):
        runs = run_configurations(**self.options())
        self.assertEqual([run["config"]["configuration"] for run in runs], list(CONFIGURATIONS))
        self.assertEqual(len({run["config"]["comparison_id"] for run in runs}), 1)
        self.assertEqual(len({run["config"]["corpus_hash"] for run in runs}), 1)
        self.assertEqual(len({run["config"]["questions_hash"] for run in runs}), 1)
        self.assertEqual(len({run["config"]["model"] for run in runs}), 1)
        for baseline, reranked in zip(runs[::2], runs[1::2]):
            self.assertEqual(baseline["config"]["candidate_pool_hash"],
                             reranked["config"]["candidate_pool_hash"])
            self.assertEqual([row["candidates"] for row in baseline["results"]],
                             [row["candidates"] for row in reranked["results"]])
        for run in runs:
            config = run["config"]
            self.assertEqual(config["metric_version"], 4)
            self.assertEqual(config["timing_version"], 2)
            self.assertIn("corpus_setup_ms", config["setup_ms"])
            self.assertEqual(len(run["results"]), 12)
            for row in run["results"]:
                self.assertEqual(len(row["end_to_end_latency_samples_ms"]), 2)
                self.assertAlmostEqual(row["end_to_end_latency_ms"],
                                       sum(row["end_to_end_latency_samples_ms"]) / 2)
                self.assertGreaterEqual(row["end_to_end_latency_ms"], 0)
                self.assertLessEqual(row["candidate_count"], row["unique_before_limit_count"])
                self.assertLessEqual(row["candidate_count"], row["branch_candidate_total"])
                self.assertEqual(row["returned_count"], len(row["hits"]))
            save_rag_benchmark(run)
        for row in runs[4]["results"]:
            self.assertEqual(row["candidate_count"],
                             len({hit["record_id"] for hit in row["candidates"]}))
            self.assertEqual(row["unique_before_limit_count"], len(
                {hit["record_id"] for hit in row["dense_candidates"] + row["sparse_candidates"]}))
        self.assertEqual(len(list_rag_benchmarks()), 6)
        self.assertEqual(get_rag_benchmark_results(runs[0]["id"]), runs[0]["results"])
        with closing(connect()) as connection:
            columns = {row["name"] for row in connection.execute("PRAGMA table_info(rag_benchmark_runs)")}
            self.assertTrue({"comparison_id", "retrieval_mode", "reranking",
                             "metric_version", "timing_version"}.issubset(columns))
            self.assertEqual(connection.execute(
                "SELECT COUNT(*) FROM rag_benchmark_runs WHERE comparison_id = ?",
                (runs[0]["config"]["comparison_id"],)).fetchone()[0], 6)

    def test_hard_negative_fixture_and_selected_configuration(self):
        runs = run_configurations(["sparse"], **self.options(dataset="hard_negative"))
        self.assertEqual(len(runs), 1)
        self.assertEqual(len(runs[0]["results"]), len(load_dataset("hard_negative")[1]))
        self.assertIsNone(runs[0]["summary"]["mean_dense_ms"])
        self.assertIsNotNone(runs[0]["summary"]["mean_sparse_ms"])
        self.assertGreater(sum(row["recall"] is None for row in runs[0]["results"]), 0)
        self.model.encode.assert_called()
        self.cross.predict.assert_not_called()

    def test_fixed_returned_empty_and_unanswerable_metrics(self):
        question = dict(id="q", question="where", relevant_passages=["a", "c"],
                        hard_negative_passages=["b"], category="test", answerable=True,
                        expected_answer="answer", difficulty="easy", evidence={},
                        hard_negative_reason="")
        hits = [Hit("a", 1, "a.txt", None, "a", .8),
                Hit("b", 1, "b.txt", None, "b", .7)]
        pool = dict(candidates=hits, dense_hits=hits, sparse_hits=[],
                    dense_eligible_count=2, unique_before_limit=2)
        sample = dict(retrieval_ms=2, dense_ms=2, sparse_ms=None, fusion_ms=None,
                      reranking_ms=0, end_to_end_ms=3)
        row = _result(question, pool, Ranking(hits, [], 0), [sample], 4, {"a": "a", "c": "c"})
        self.assertEqual(row["precision"], .25)
        self.assertEqual(row["returned_precision"], .5)
        self.assertEqual(row["candidate_recall"], .5)
        self.assertEqual(row["recall"], .5)
        self.assertTrue(row["hard_negative_hit"])
        empty_pool = dict(candidates=[], dense_hits=[], sparse_hits=[],
                          dense_eligible_count=0, unique_before_limit=0)
        empty = _result(question, empty_pool, Ranking([], [], 0), [sample], 4,
                        {"a": "a", "c": "c"})
        self.assertIsNone(empty["returned_precision"])
        self.assertEqual(empty["precision"], 0)
        unanswerable = _result(dict(question, relevant_passages=[], answerable=False,
                                    expected_answer=None), pool, Ranking(hits, [], 0),
                               [sample], 4, {})
        self.assertIsNone(unanswerable["recall"])
        self.assertEqual(unanswerable["unsupported_candidates"], 2)
        summary = summarize_comparison([row, empty, unanswerable])
        self.assertEqual(summary["precision"], .125)
        self.assertEqual(summary["returned_precision"], .25)
        self.assertEqual(summary["returned_precision_denominator"], 2)
        self.assertEqual(summary["unsupported_rate"], 1)
        self.assertEqual(summary["mean_returned_count"], 4 / 3)

    def test_hybrid_threshold_filters_dense_branch_only_and_preserves_ranks(self):
        dense = [Hit("low", 1, "low.txt", None, "low", .2),
                 Hit("shared", 1, "shared.txt", None, "shared", .8)]
        sparse = [Hit("shared", 1, "shared.txt", None, "shared", 0, bm25_score=2,
                      sparse_rank=1),
                  Hit("sparse", 1, "sparse.txt", None, "sparse", 0, bm25_score=1,
                      sparse_rank=2)]
        index = Mock()
        index.search.return_value = sparse
        settings = dict(dense_k=2, sparse_k=2, threshold=.5, rrf_k=60,
                        fused_limit=3)
        with patch("comparative_benchmark.embed_question", return_value=[1, 0]), \
             patch("comparative_benchmark.query_collection", return_value=dense):
            pool = _pool("question", "hybrid", Mock(), self.model, index, settings)
        self.assertEqual(pool["dense_eligible_count"], 1)
        self.assertEqual([hit.record_id for hit in pool["candidates"]], ["shared", "sparse"])
        self.assertEqual(pool["candidates"][0].dense_rank, 2)
        self.assertAlmostEqual(pool["candidates"][0].rrf_score, 1 / 62 + 1 / 61)
        self.assertIsNone(pool["candidates"][1].dense_rank)

    def test_legacy_sqlite_migration_keeps_rows(self):
        path = Path(os.environ["AI_LAB_DB_PATH"])
        with closing(sqlite3.connect(path)) as connection:
            connection.execute("CREATE TABLE rag_benchmark_runs (id TEXT PRIMARY KEY, "
                               "created_at TEXT NOT NULL, config_json TEXT NOT NULL, "
                               "summary_json TEXT NOT NULL, results_json TEXT NOT NULL)")
            connection.execute("INSERT INTO rag_benchmark_runs VALUES "
                               "('old', '2025-01-01', '{\"dataset\":\"old\"}', '{}', '[]')")
            connection.commit()
        with closing(connect()) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM rag_benchmark_runs")
                             .fetchone()[0], 1)
            self.assertIn("retrieval_mode", {row["name"] for row in connection.execute(
                "PRAGMA table_info(rag_benchmark_runs)")})
        self.assertEqual(list_rag_benchmarks()[0]["id"], "old")

    def test_group_persistence_rolls_back_on_failure(self):
        first = dict(id="first", timestamp="2026-01-01", config={"dataset": "test"},
                     summary={}, results=[])
        broken = dict(first, id="broken", results={"invalid"})
        with self.assertRaises(TypeError):
            save_rag_benchmarks([first, broken])
        self.assertEqual(list_rag_benchmarks(), [])

    def test_page_runs_selected_configuration(self):
        page = Path(__file__).parent / "lab_pages" / "rag_benchmarking.py"

        def run(configurations, **kwargs):
            return run_configurations(configurations, model_loader=lambda: self.model,
                                      reranker_loader=lambda: self.cross, **kwargs)

        with patch("comparative_benchmark.run_configurations", side_effect=run):
            app = AppTest.from_file(str(page), default_timeout=60).run()
            app.multiselect[0].set_value(["sparse"])
            app.button[2].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(list_rag_benchmarks()), 1)
            self.assertEqual(list_rag_benchmarks()[0]["config"]["retrieval_mode"], "sparse")
            self.assertTrue(app.dataframe)
