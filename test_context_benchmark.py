"""Offline regression checks for versioned context comparisons."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from context_benchmark import _row, evidence_retention, run_context_benchmark, summarize
from database import get_rag_benchmark_results, list_rag_benchmarks, save_rag_benchmarks
from model_config import DEFAULT_MODEL
from inference import InferenceResult
from rag import Answer
from retrieval import Hit
from test_context_optimization import Model, hit


class ContextBenchmarkTests(unittest.TestCase):
    def test_evidence_requires_labelled_text_even_if_chunk_id_survives(self):
        item = dict(relevant_passages=["a"], evidence={"a": "The river is wide."})
        self.assertEqual(evidence_retention(item, [hit("a", "The market sells bread.")])["lost"], ["a"])
        self.assertEqual(evidence_retention(item, [hit("b", "The river is wide.")])["retained"], ["a"])

    def test_retrieval_only_rows_keep_question_and_make_no_inference_calls(self):
        item = dict(id="q", question="Where is the river?", expected_answer="wide",
                    relevant_passages=["a"], evidence={"a": "The river is wide."})
        rows = [hit("a", "The river is wide. The market sells bread."),
                hit("b", "Other source.")]
        with patch("context_benchmark.generate_answer") as generate:
            baseline = _row(item, rows, 2.0, "baseline", DEFAULT_MODEL, Model(), False, generate, 2)
            compressed = _row(item, rows, 2.0, "compression", DEFAULT_MODEL, Model(), False, generate, 2)
        generate.assert_not_called()
        self.assertEqual(baseline["retrieval_precision"], 0.5)
        self.assertEqual(compressed["relevant_evidence_retained"], ["a"])
        self.assertEqual(baseline["question"], item["question"])
        self.assertEqual(baseline["retrieval_ids"], compressed["retrieval_ids"])
        self.assertEqual(compressed["api_requests"], 0)

    def test_generation_accounting_uses_mocked_provider_usage(self):
        item = dict(id="q", question="Where is the river?", expected_answer="wide",
                    relevant_passages=["a"], evidence={"a": "The river is wide."})
        response = InferenceResult(DEFAULT_MODEL, {}, {}, "The river is wide. [S1]", 200,
                                   0.02, 120, 10, 130, "stop")
        answer = Answer(response.answer, ("S1",), None, response)
        row = _row(item, [hit("a", "The river is wide.")], 2.0, "baseline",
                   DEFAULT_MODEL, Model(), True, lambda prepared: answer, 1)
        self.assertEqual(row["api_requests"], 1)
        self.assertEqual(row["provider_input_tokens"], 120)
        self.assertEqual(row["provider_output_tokens"], 10)
        self.assertEqual(row["generation_accuracy"], 1)
        self.assertIsNone(row["faithfulness"])

    def test_generation_requires_explicit_action(self):
        with self.assertRaisesRegex(ValueError, "explicit"):
            run_context_benchmark(generation=True)

    def test_ordering_comparison_reuses_frozen_ranking(self):
        item = dict(id="q", question="Where is the river?", expected_answer="wide",
                    relevant_passages=["a"], evidence={"a": "The river is wide."})
        passages = {"a": "The river is wide.", "b": "Other source.", "c": "Third source."}
        rows = [hit("a", passages["a"]), hit("b", passages["b"]), hit("c", passages["c"])]

        @contextmanager
        def fake_store(_):
            yield object()

        with patch("context_benchmark.load_dataset", return_value=(passages, [item])), \
             patch("context_benchmark.open_store", fake_store), \
             patch("context_benchmark._prepare_collection", return_value=object()), \
             patch("context_benchmark._pool", return_value=dict(candidates=rows)) as pool, \
             patch("context_benchmark.rank_candidates", return_value=SimpleNamespace(hits=rows)):
            runs = run_context_benchmark(["descending", "ascending", "boundary"],
                                         mode="dense", top_k=3, candidate_k=3,
                                         model_loader=lambda: Model())
        self.assertEqual(pool.call_count, 1)
        by_config = {run["config"]["configuration"]: run["results"][0] for run in runs}
        self.assertTrue(all(row["retrieval_ids"] == ["a", "b", "c"]
                            for row in by_config.values()))
        self.assertEqual(by_config["descending"]["final_ids"], ["a", "b", "c"])
        self.assertEqual(by_config["ascending"]["final_ids"], ["c", "b", "a"])
        self.assertEqual(by_config["boundary"]["final_ids"], ["a", "c", "b"])

    def test_summary_and_persistence_keep_historical_versions(self):
        row = dict(retrieval_recall=1.0, retrieval_precision=0.5, retrieval_mrr=1.0,
                   evidence_retention=1.0, relevant_evidence_lost=[], original_context_tokens=100,
                   final_context_tokens=50, percentage_token_reduction=50, optimisation_ms=2,
                   end_to_end_ms=3, generation_accuracy=None, citation_validity=None,
                   api_requests=0, provider_input_tokens=None, provider_output_tokens=None)
        self.assertEqual(summarize([row])["percentage_token_reduction"], 50)
        self.assertIsNone(summarize([row])["faithfulness"])
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "os.environ", AI_LAB_DB_PATH=str(Path(folder) / "history.db")):
            old = dict(id="old", timestamp="2020-01-01", config=dict(metric_version=4),
                       summary=dict(precision=0), results=[dict(old=True)])
            new = dict(id="new", timestamp="2026-01-01",
                       config=dict(metric_version=7, benchmark_family="context"),
                       summary=summarize([row]), results=[row])
            save_rag_benchmarks([old, new])
            versions = {run["id"]: run["config"]["metric_version"] for run in list_rag_benchmarks()}
            self.assertEqual(versions, {"old": 4, "new": 7})
            self.assertEqual(get_rag_benchmark_results("old"), [dict(old=True)])


if __name__ == "__main__":
    unittest.main()
