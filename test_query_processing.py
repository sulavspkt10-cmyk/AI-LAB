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
from database import (save_rag_benchmarks, get_rag_benchmark_results, list_rag_benchmarks,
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
        sentence = process_query("How can I lose weight?", "expansion", max_expansion_terms=2)
        self.assertEqual(sentence.generated_queries, ("How can I lose weight? loss",))
        self.assertFalse(sentence.information)
        unmatched = process_query("How does ERR_50281 work?", "expansion")
        self.assertEqual(unmatched.generated_queries, ("How does ERR_50281 work?",))
        self.assertIn("No local expansion terms matched", unmatched.information[0])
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

    def test_llm_expansion_merges_suggestions_independently_of_query_limit(self):
        question = "How can I lose weight?"
        response = Mock(answer=json.dumps({"queries": [
            "How can I lose weight? weight loss",
            "How can I lose weight? exercise",
            "How can I lose weight? healthy diet"]}),
            input_tokens=19, output_tokens=24, total_tokens=43)
        llm = Mock(return_value=response)
        for maximum in (3, 5):
            result = process_query(question, "expansion", "llm", max_queries=maximum,
                                   max_expansion_terms=2, llm=llm)
            self.assertEqual(result.generated_queries,
                             ("How can I lose weight? loss exercise",))
            self.assertFalse(result.fallback)
            self.assertEqual((result.api_request_count, result.total_tokens), (1, 43))
        prompt = llm.call_args.kwargs["system_prompt"]
        self.assertIn("exactly one complete expanded search query", prompt)
        self.assertEqual(llm.call_args.kwargs["response_format"], {"type": "json_object"})

    def test_llm_expansion_safeguards_and_fallback(self):
        question = "How can I fix ERR_50281 in C++?"
        good = Mock(answer=json.dumps({"queries": [question + " debugging"]}),
                    input_tokens=1, output_tokens=1, total_tokens=2)
        self.assertEqual(process_query(question, "expansion", "llm", llm=Mock(return_value=good))
                         .generated_queries, (question + " debugging",))
        bad = Mock(answer=json.dumps({"queries": ["How can I fix the error? improvements"]}),
                   input_tokens=1, output_tokens=1, total_tokens=2)
        result = process_query(question, "expansion", "llm", llm=Mock(return_value=bad))
        self.assertTrue(result.fallback)
        self.assertEqual(result.generated_queries, (question,))
        malformed = process_query(question, "expansion", "llm",
                                  llm=Mock(return_value=Mock(answer="not json", input_tokens=None,
                                                               output_tokens=None, total_tokens=None)))
        self.assertTrue(malformed.fallback)

    def test_decomposition_collective_coverage_and_standalone_context(self):
        question = "What is Python and how does it differ from Java?"
        valid = ["What is Python?", "How does Python differ from Java?"]
        response = Mock(answer=json.dumps({"queries": valid}), input_tokens=12,
                        output_tokens=18, total_tokens=30)
        llm = Mock(return_value=response)
        result = process_query(question, "decomposition", "llm", max_queries=3, llm=llm)
        self.assertEqual(result.generated_queries, tuple(valid))
        self.assertFalse(result.fallback)
        self.assertEqual((result.api_request_count, result.total_tokens), (1, 30))
        self.assertIn("comparison subquestion must name both", llm.call_args.kwargs["system_prompt"])

        for missing in (["What is Python?", "How does Python differ?"],
                        ["What is Python?", "What is Java?"],
                        ["What is Python?", "How does it differ from Java?"],
                        ["What is Python?", "How does Python differ from Ruby?"]):
            with self.subTest(missing=missing):
                self.assertRaises(ValueError, validate_llm_output,
                                  json.dumps({"queries": missing}), "decomposition", question, 3)

    def test_decomposition_malformed_and_provider_fallback(self):
        question = "What is Python and how does it differ from Java?"
        for raw in ("not json", '{"queries": []}', '{"queries": "Python"}'):
            with self.subTest(raw=raw):
                result = process_query(question, "decomposition", "llm",
                                       llm=Mock(return_value=Mock(answer=raw, input_tokens=None,
                                                                    output_tokens=None, total_tokens=None)))
                self.assertTrue(result.fallback)
                self.assertEqual(result.generated_queries, (question,))
                self.assertTrue(result.warnings)
        failed = process_query(question, "decomposition", "llm",
                               llm=Mock(side_effect=InferenceError("rate limit")))
        self.assertTrue(failed.fallback)
        self.assertEqual(failed.generated_queries, (question,))

    def test_rewrite_and_multi_query_keep_per_query_constraints(self):
        original = "Compare Python and Java in 2025"
        missing = json.dumps({"queries": ["Compare Python in 2025"]})
        for strategy in ("rewriting", "multi_query"):
            with self.subTest(strategy=strategy):
                self.assertRaises(ValueError, validate_llm_output,
                                  missing, strategy, original, 2)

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
        self.assertEqual(runs[0]["config"]["metric_version"], 6)
        self.assertEqual(runs[0]["config"]["returned_precision_population"], "answerable_nonempty")
        save_rag_benchmarks(runs)
        save_query_transformations(transformations)
        self.assertEqual(get_rag_benchmark_results(runs[0]["id"]), runs[0]["results"])
        self.assertEqual(list_rag_benchmarks()[0]["config"]["metric_version"], 6)
        self.assertEqual(load_query_transformations(), transformations)
        cached_runs, _ = run_query_benchmark(["original"], smoke=True, mode="sparse",
                                             cached=load_query_transformations(),
                                             model_loader=lambda: model)
        self.assertEqual(cached_runs[0]["summary"]["api_requests"], 0)
        self.assertEqual(cached_runs[0]["config"]["transformation_source"], "cached")


if __name__ == "__main__":
    unittest.main()
