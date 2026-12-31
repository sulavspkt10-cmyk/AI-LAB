"""Offline structured judge and request-planning regressions."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from inference import InferenceError, InferenceResult
from context_optimization import ContextOptions
from llm_judge import (evidence_snapshot, judge, request_plan, unique_pairs,
                       validate_listwise, validate_pairwise, validate_pointwise)
from model_config import DEFAULT_MODEL
from rag import prepare_answer
from retrieval import Hit, SearchResult


def response(text):
    return InferenceResult(DEFAULT_MODEL, {}, {}, text, 200, 0.1, 20, 10, 30, "stop")


def faithful():
    return json.dumps(dict(criterion="faithfulness", score=0.5, label="pass",
                           claims=[dict(claim="The river flows north.", verdict="supported",
                                        evidence_ids=["S1"], explanation="S1 says so."),
                                   dict(claim="It is red.", verdict="unsupported",
                                        evidence_ids=[], explanation="No color evidence.")],
                           counts=dict(supported=1, unsupported=1, contradicted=0),
                           explanation="One of two claims is supported."))


class JudgeTests(unittest.TestCase):
    def test_claim_level_score_and_evidence_validation(self):
        parsed = validate_pointwise(faithful(), "faithfulness", ["S1"])
        self.assertEqual(parsed["score"], 0.5)
        bad = json.loads(faithful())
        bad["claims"][1]["verdict"] = "contradicted"
        with self.assertRaises(ValueError):
            validate_pointwise(json.dumps(bad), "faithfulness", ["S1"])
        bad = json.loads(faithful())
        bad["score"] = 0
        with self.assertRaises(ValueError):
            validate_pointwise(json.dumps(bad), "faithfulness", ["S1"])
        bad = json.loads(faithful())
        bad["claims"][0]["evidence_ids"] = ["S2"]
        with self.assertRaises(ValueError):
            validate_pointwise(json.dumps(bad), "faithfulness", ["S1"])

    def test_pointwise_and_malformed_response(self):
        api = Mock(return_value=response(faithful()))
        attempt = judge("pointwise", "faithfulness", "Where?", {"a": "It flows north."},
                        [dict(id="S1", text="It flows north.")], inference=api)
        self.assertEqual(attempt.status, "success")
        self.assertEqual(attempt.api_requests, 1)
        self.assertEqual(attempt.total_tokens, 30)
        self.assertEqual(api.call_args.kwargs["response_format"], {"type": "json_object"})
        self.assertNotIn("generation_model", api.call_args.args[0])
        malformed = judge("pointwise", "faithfulness", "Where?", {"a": "North."},
                          [dict(id="S1", text="North.")],
                          inference=Mock(return_value=response("not json")))
        self.assertEqual(malformed.status, "invalid_response")
        self.assertIsNone(malformed.result)
        self.assertEqual(malformed.failed_requests, 0)
        empty = judge("pointwise", "faithfulness", "Where?", {"a": "North."},
                      [dict(id="S1", text="North.")],
                      inference=Mock(return_value=response("")))
        self.assertEqual(empty.status, "invalid_response")

    def test_missing_reviewed_reference_skips_api(self):
        api = Mock()
        attempt = judge("pointwise", "factual_correctness", "Q", {"a": "A"}, [], inference=api)
        self.assertEqual(attempt.status, "unavailable_reference")
        self.assertEqual(attempt.api_requests, 0)
        api.assert_not_called()
        no_review = judge("pointwise", "factual_correctness", "Q", {"a": "A"}, [],
                          reference="Draft answer", inference=api)
        self.assertEqual(no_review.status, "unavailable_reference")
        api.assert_not_called()

    def test_nonfaithfulness_label_and_duplicate_json_validation(self):
        valid = '{"criterion":"answer_relevance","score":0.8,"label":"pass","explanation":"Direct."}'
        self.assertEqual(validate_pointwise(valid, "answer_relevance")["score"], 0.8)
        with self.assertRaises(ValueError):
            validate_pointwise(valid.replace('"pass"', '"fail"'), "answer_relevance")
        with self.assertRaises(ValueError):
            validate_pointwise('{"criterion":"answer_relevance","criterion":"answer_relevance"}',
                               "answer_relevance")

    def test_provider_failure_is_not_zero_score(self):
        api = Mock(side_effect=InferenceError("Groq's rate limit was reached.", latency_seconds=0.2))
        attempt = judge("pointwise", "answer_relevance", "Q", {"a": "A"}, [], inference=api)
        self.assertEqual(attempt.status, "failed_request")
        self.assertIsNone(attempt.result)
        self.assertEqual(attempt.failed_requests, 1)
        self.assertEqual(attempt.retries, 0)
        with patch.dict("os.environ", GROQ_API_KEY="secret-test-credential"):
            leaked = judge("pointwise", "answer_relevance", "Q", {"a": "secret-test-credential"},
                           [], inference=Mock(side_effect=InferenceError(
                               "secret-test-credential No request was sent")))
        self.assertNotIn("secret-test-credential", leaked.prompt)
        self.assertNotIn("secret-test-credential", leaked.error)
        self.assertEqual(leaked.api_requests, 0)

    def test_pairwise_mapping_reversal_and_ties(self):
        self.assertEqual(validate_pairwise('{"winner":"A","reason":"better"}', ["x", "y"])["winner_id"], "x")
        self.assertEqual(validate_pairwise('{"winner":"A","reason":"better"}', ["y", "x"])["winner_id"], "y")
        self.assertIsNone(validate_pairwise('{"winner":"Tie","reason":"equal"}', ["x", "y"])["winner_id"])
        self.assertEqual(unique_pairs(["a", "b", "c"]), [("a", "b"), ("a", "c"), ("b", "c")])
        api = Mock(return_value=response('{"winner":"B","reason":"more complete"}'))
        attempt = judge("pairwise", "completeness", "Q", {"y": "Y", "x": "X"}, [],
                        presentation_order=["y", "x"], inference=api)
        self.assertEqual(attempt.result["winner_id"], "x")

    def test_listwise_ties_missing_and_duplicate_ids(self):
        good = '{"ranking":[["a"],["b","c"]],"reason":"close"}'
        self.assertEqual(validate_listwise(good, ["a", "b", "c"])["ranking"][1], ["b", "c"])
        with self.assertRaises(ValueError):
            validate_listwise(good, ["a", "b", "c"], allow_ties=False)
        for ranking in ('[["a"],["b"]]', '[["a"],["b"],["b"]]'):
            with self.assertRaises(ValueError):
                validate_listwise('{"ranking":'+ranking+',"reason":"bad"}', ["a", "b", "c"])

    def test_snapshot_contains_only_supplied_evidence_and_original_question(self):
        row = Hit("a", 1, "f.txt", None, "Supplied passage.", 0.9)
        prepared = prepare_answer("Original question?", SearchResult([row], 0, 0, "sparse"),
                                  -1, DEFAULT_MODEL)
        snapshot, digest = evidence_snapshot(prepared)
        self.assertEqual(snapshot["question"], "Original question?")
        self.assertEqual(snapshot["evidence"][0]["text"], "Supplied passage.")
        self.assertEqual(len(digest), 64)
        duplicate = Hit("b", 2, "f.txt", None, "Supplied passage.", 0.8)
        optimised = prepare_answer("Original question?", SearchResult([row, duplicate], 0, 0, "sparse"),
                                   -1, DEFAULT_MODEL,
                                   context_options=ContextOptions(deduplicate_text=True))
        after, _ = evidence_snapshot(optimised)
        self.assertEqual(len(after["evidence"]), 1)
        self.assertEqual(after["evidence"][0]["text"], "Supplied passage.")

    def test_planned_counts(self):
        self.assertEqual(request_plan(2, 3, 2, "pairwise", orders=2, repeats=2,
                                      generation_models=["m1", "m2"], reuse_saved=False),
                         dict(generation_requests=4, judge_requests=48, total_requests=52))


if __name__ == "__main__":
    unittest.main()
