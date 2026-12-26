"""Offline checks for Stage 11 processing and candidate fusion."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from inference import InferenceError
from query_processing import (ProcessedQuery, normalize, process_query,
                              retrieve_processed, validate_llm_output)
from retrieval import Hit, SearchResult
from sparse_retrieval import tokenize
from query_benchmark import run_query_benchmark
from rag import answer_question
from database import (save_rag_benchmarks, get_rag_benchmark_results,
                      save_query_transformations, load_query_transformations)
from test_embeddings import fake_model
import test_vector_store


def hit(key):
    return Hit(key, 1, "source.txt", None, key, .8, {})


class QueryProcessingTests(unittest.TestCase):
    def test_conservative_normalisation_and_technical_terms(self):
        query = "  Not  C++ / C#  ERR_50281;  3.14 ms  10.0.0.1  "
        self.assertEqual(normalize(query), "Not C++ / C# ERR_50281; 3.14 ms 10.0.0.1")
        self.assertIn("err_50281", tokenize(normalize(query, lowercase=True)))
        self.assertIn("C++", normalize(query))

    def test_rule_rewrite_expansion_and_limits(self):
        self.assertEqual(process_query("Please tell me the tuition?", "rewriting").generated_queries,
                         ("the tuition",))
        self.assertEqual(process_query("tuition", "expansion", max_expansion_terms=0).generated_queries,
                         ("tuition",))
        self.assertEqual(process_query("tuition", "expansion").generated_queries,
                         ("tuition fees",))
        self.assertEqual(process_query("tuition refund", "multi_query", max_queries=2).generated_queries,
                         ("tuition refund", "tuition refund fees"))

    def test_structured_llm_drift_and_fallback(self):
        query = "Not C++ ERR_50281 in 2025?"
        self.assertRaises(ValueError, validate_llm_output, "not json", "rewriting", query, 1)
        self.assertRaises(ValueError, validate_llm_output, '{"queries": []}', "rewriting", query, 1)
        self.assertRaises(ValueError, validate_llm_output,
                          json.dumps({"queries": ["C++ ERR_50281 in 2025"]}), "rewriting", query, 1)
        response = Mock(answer=json.dumps({"queries": [query]}), input_tokens=10,
                        output_tokens=5, total_tokens=15)
        processed = process_query(query, "multi_query", "llm", llm=Mock(return_value=response))
        self.assertEqual(processed.generated_queries, (query,))
        self.assertEqual((processed.api_request_count, processed.total_tokens), (1, 15))
        failed = process_query(query, "rewriting", "llm",
                               llm=Mock(side_effect=InferenceError("rate limit")))
        self.assertTrue(failed.fallback)
        self.assertEqual(failed.generated_queries, (query,))
        self.assertEqual(failed.api_request_count, 1)

    def test_fusion_provenance_coverage_and_original_question(self):
        processed = ProcessedQuery("Original question", "decomposition", ("part A", "part B"), "llm")
        calls = []
        def retrieve(query, mode, **kwargs):
            calls.append(query)
            return SearchResult([hit("a"), hit("shared")] if query == "part A"
                                else [hit("b"), hit("shared")], .01, 0, mode)
        result = retrieve_processed(processed, mode="sparse", candidate_limit=2,
                                    final_k=2, coverage=True, retriever=retrieve)
        self.assertEqual(calls, ["part A", "part B"])
        self.assertEqual([row.record_id for row in result.candidates.hits], ["a", "b"])
        self.assertEqual(result.provenance["shared"], (0, 1))
        self.assertEqual(result.processed.original_query, "Original question")
        self.assertEqual(len({row.record_id for row in result.candidates.hits}), 2)

    def test_rag_keeps_original_question_with_processed_search(self):
        processed = ProcessedQuery("Original question", "rewriting", ("search terms",), "rule")
        with patch("rag.retrieve_processed") as search, patch("rag.generate_answer") as generate:
            search.return_value.final = SearchResult([], 0, 0, "sparse")
            answer_question("Original question", mode="sparse", processed=processed)
            self.assertIn("Original question", generate.call_args.args[0].prompt)
            self.assertNotIn("search terms", generate.call_args.args[0].prompt)

    def test_smoke_benchmark_and_cache_persistence(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict(os.environ,
                                     AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma"),
                                     AI_LAB_DB_PATH=str(Path(folder.name) / "history.db")))
        model = fake_model()
        model.max_seq_length = 512
        runs, transformations = run_query_benchmark(["original", "normalisation"],
                                                     smoke=True, mode="sparse",
                                                     model_loader=lambda: model)
        self.assertEqual(len(runs), 2)
        self.assertEqual(len(runs[0]["results"]), 5)
        save_rag_benchmarks(runs)
        save_query_transformations(transformations)
        self.assertEqual(get_rag_benchmark_results(runs[0]["id"]), runs[0]["results"])
        self.assertEqual(load_query_transformations(), transformations)
        cached_runs, _ = run_query_benchmark(["original"], smoke=True, mode="sparse",
                                             cached=load_query_transformations(),
                                             model_loader=lambda: model)
        self.assertEqual(cached_runs[0]["summary"]["api_requests"], 0)
        self.assertEqual(cached_runs[0]["config"]["transformation_source"], "cached")


if __name__ == "__main__":
    unittest.main()
