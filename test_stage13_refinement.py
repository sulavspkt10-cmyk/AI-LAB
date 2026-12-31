"""Stage 13.1 offline schema, fixture, preview and accounting regressions."""

from pathlib import Path
from contextlib import closing
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from inference import InferenceResult
from llm_judge import judge, validate_listwise
from meta_evaluation import binary_from_score, classification_metrics
from model_config import DEFAULT_MODEL
from stage13_requests import actual_counts, judge_plan, submitted_preview
from stage13_store import (ORION_ANSWERS, ORION_EVIDENCE, ORION_QUESTION,
                           create_orion_fixtures, create_run, list_answers,
                           list_attempts, list_generation_attempts, list_human_labels,
                           list_references, save_answer, save_attempt, save_fixture)
from database import list_rag_benchmarks, save_rag_benchmark


def response(text):
    return InferenceResult(DEFAULT_MODEL, {}, {}, text, 200, 0.1, 20, 10, 30, "stop")


class RefinementTests(unittest.TestCase):
    def test_additive_migration_keeps_prior_judge_answers_and_attempts(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,
                AI_LAB_DB_PATH=str(Path(folder) / "old.db")):
            snapshot = {"question": "Q", "evidence": [{"id": "S1", "text": "Fact"}]}
            from hashlib import sha256
            digest = sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            answer_id = save_answer("q", "Q", "A", snapshot, digest)
            run_id = create_run({"method": "pointwise"})
            attempt = judge("pointwise", "answer_relevance", "Q", {answer_id: "A"},
                            snapshot["evidence"], inference=Mock(return_value=response(
                                '{"criterion":"answer_relevance","score":1,"label":"pass","explanation":"Direct"}')))
            save_attempt(run_id, [answer_id], attempt, partition="calibration", evidence_hash=digest)
            with closing(sqlite3.connect(Path(folder) / "old.db")) as connection:
                connection.execute("ALTER TABLE judge_answers DROP COLUMN source_type")
                connection.execute("ALTER TABLE judge_answers DROP COLUMN fixture_description")
                connection.execute("ALTER TABLE judge_evaluations DROP COLUMN response_excerpt")
                connection.commit()
            self.assertEqual(list_answers()[0]["id"], answer_id)
            self.assertEqual(list_answers()[0]["source_type"], "generated")
            self.assertEqual(list_attempts(run_id)[0]["status"], "success")

    def test_mocked_claim_verdicts_keep_unsupported_and_contradicted_distinct(self):
        evidence = [{"id": "S1", "text": ORION_EVIDENCE}]
        for answer, verdict, references in ((ORION_ANSWERS["unsupported"], "unsupported", []),
                                            (ORION_ANSWERS["contradicted"], "contradicted", ["S1"])):
            payload = {"criterion": "faithfulness", "score": 0.5, "label": "pass",
                       "claims": [{"claim": "Authentication service fails", "verdict": "supported",
                                   "evidence_ids": ["S1"], "explanation": "Supported by S1"},
                                  {"claim": "Additional assertion", "verdict": verdict,
                                   "evidence_ids": references, "explanation": "Compared with S1"}],
                       "counts": {"supported": 1, "unsupported": int(verdict == "unsupported"),
                                  "contradicted": int(verdict == "contradicted")},
                       "explanation": "One claim is unsupported or contradicted."}
            attempt = judge("pointwise", "faithfulness", ORION_QUESTION, {"answer-id": answer},
                            evidence, inference=Mock(return_value=response(json.dumps(payload))))
            self.assertEqual(attempt.status, "success")
            self.assertEqual(attempt.result["claims"][1]["verdict"], verdict)

    def test_listwise_aliases_ties_and_strict_rejection(self):
        ids = ["stable-one", "stable-two", "stable-three"]
        api = Mock(return_value=response('{"ranking":[["A1"],["A2","A3"]],"reason":"close"}'))
        attempt = judge("listwise", "faithfulness", "Q", dict(zip(ids, ["one", "two", "three"])),
                        [{"id": "S1", "text": "Evidence"}], inference=api)
        self.assertEqual(attempt.status, "success")
        self.assertEqual(attempt.result["ranking"], [[ids[0]], ids[1:]])
        prompt = json.loads(api.call_args.args[0])
        self.assertEqual(list(prompt["answers"]), ["A1", "A2", "A3"])
        self.assertEqual(prompt["output_schema"]["ranking"], [["A1"], ["A2"], ["A3"]])
        self.assertIsNone(attempt.response_excerpt)
        for ranking in ([[], ["A1"], ["A2"], ["A3"]],
                        [["A1"], ["A2"]], [["A1"], ["A2"], ["A2"]],
                        [["A1"], ["A2"], ["A4"]], ["A1", "A2", "A3"],
                        {"A1": 1}):
            with self.subTest(ranking=ranking), self.assertRaises(ValueError):
                validate_listwise(json.dumps({"ranking": ranking, "reason": "x"}),
                                  ["A1", "A2", "A3"])
        with self.assertRaises(ValueError):
            validate_listwise('{"ranking":[["A1","A2"],["A3"]],"reason":"x"}',
                              ["A1", "A2", "A3"], allow_ties=False)

    def test_invalid_http_200_is_provider_success_not_valid_evaluation(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,
                AI_LAB_DB_PATH=str(Path(folder) / "judge.db"),
                GROQ_API_KEY="gsk_testsecretcredential12345"):
            attempt = judge("listwise", "faithfulness", "Q", {"id1": "one", "id2": "two"},
                            [], inference=Mock(return_value=response(
                                '{"ranking":["A1","A2"],"reason":"gsk_testsecretcredential12345"}')))
            self.assertEqual(attempt.status, "invalid_response")
            self.assertNotIn("gsk_testsecretcredential12345", attempt.response_excerpt)
            counts = actual_counts([attempt])
            self.assertEqual(counts["actual_judge_requests"], 1)
            self.assertEqual(counts["successful_provider_responses"], 1)
            self.assertEqual(counts["provider_failures"], 0)
            self.assertEqual(counts["valid_evaluations"], 0)
            self.assertEqual(counts["invalid_evaluations"], 1)
            run_id = create_run({"method": "listwise"})
            save_attempt(run_id, ["id1", "id2"], attempt,
                         partition="calibration", evidence_hash="fixture-hash")
            self.assertIn("[REDACTED]", list_attempts(run_id)[0]["response_excerpt"])

    def test_fixture_provenance_local_creation_and_historical_preservation(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,
                AI_LAB_DB_PATH=str(Path(folder) / "fixtures.db")):
            save_rag_benchmark(dict(id="historical", timestamp="2020", config={},
                                    summary={}, results=[]))
            with patch("llm_judge.generate_response") as api:
                ids = create_orion_fixtures()
                self.assertEqual(len(ids), 4)
                manual = save_fixture("manual-q", "Q", "A", [{"id": "E1", "text": "Fact"}],
                                      description="author controlled", reference_answer="A",
                                      reference_state="reviewed", reference_reviewer="reviewer")
                api.assert_not_called()
            rows = {row["id"]: row for row in list_answers()}
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[manual]["source_type"], "manual_fixture")
            self.assertEqual(rows[manual]["fixture_description"], "author controlled")
            self.assertEqual(rows[manual]["evidence_snapshot"]["evidence"],
                             [{"id": "E1", "text": "Fact"}])
            self.assertIsNone(rows[manual]["generation_model"])
            self.assertIsNone(rows[manual]["total_tokens"])
            self.assertTrue(all(rows[key]["source_type"] == "synthetic_fixture" for key in ids.values()))
            self.assertEqual(ORION_QUESTION, rows[ids["faithful"]]["question"])
            self.assertEqual(ORION_EVIDENCE, rows[ids["faithful"]]["evidence_snapshot"]["evidence"][0]["text"])
            self.assertEqual(ORION_ANSWERS["contradicted"], rows[ids["contradicted"]]["answer"])
            self.assertEqual(len(list_references()), 1)
            self.assertEqual(len(list_human_labels()), 0)
            self.assertEqual(len(list_generation_attempts()), 0)
            self.assertEqual(list_rag_benchmarks()[0]["id"], "historical")

    def test_submitted_preview_counts_and_classification_policies(self):
        answers = {"a": {"question_id": "q", "partition": "calibration", "generation_model": None},
                   "b": {"question_id": "q", "partition": "calibration", "generation_model": None}}
        specs = [(["a"], "faithfulness", DEFAULT_MODEL),
                 (["a"], "factual_correctness", DEFAULT_MODEL)]
        plan = judge_plan(specs, answers, lambda *_: None, method="pointwise",
                          presentation_orders=1)
        self.assertEqual(plan["planned_judge_requests"], 1)
        self.assertEqual(plan["skipped_missing_reference"], 1)
        preview = submitted_preview("pointwise", {"specs": specs}, plan)
        self.assertEqual(preview["plan"], plan)
        self.assertEqual(preview["fingerprint"], submitted_preview(
            "pointwise", {"specs": specs}, plan)["fingerprint"])
        self.assertNotEqual(preview["fingerprint"], submitted_preview(
            "pointwise", {"specs": specs[:1]}, plan)["fingerprint"])
        self.assertEqual(binary_from_score(0.2, "faithfulness", 0.5), "unfaithful")
        self.assertEqual(binary_from_score(0.8, "answer_relevance", 0.5), "pass")
        self.assertIsNone(classification_metrics([])["f1"])
        pairs = [("unfaithful", "unfaithful"), ("faithful", "unfaithful"),
                 ("faithful", "faithful")]
        self.assertEqual(classification_metrics(pairs)["confusion_matrix"],
                         {"TP": 1, "FP": 1, "FN": 0, "TN": 1})
        self.assertEqual(classification_metrics(pairs, positive="faithful")["confusion_matrix"],
                         {"TP": 1, "FP": 0, "FN": 1, "TN": 1})

    def test_fixture_form_and_preview_submit_do_not_call_provider(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,
                AI_LAB_DB_PATH=str(Path(folder) / "studio.db")):
            page = Path(__file__).parent / "lab_pages" / "advanced_evaluation.py"
            with patch("llm_judge.generate_response") as judge_api, \
                 patch("inference.generate_response") as generation_api:
                app = AppTest.from_file(str(page)).run()
                next(item for item in app.text_input if item.label == "Fixture question identifier").set_value("fq")
                next(item for item in app.text_area if item.label == "Fixture original question").set_value("Q")
                next(item for item in app.text_area if item.label == "Fixture answer text").set_value("A")
                next(item for item in app.text_area if item.label.startswith("Exact supplied evidence")).set_value(
                    '[{"id":"S1","text":"Fact."}]')
                next(item for item in app.button if item.label == "Save manual fixture locally").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(list_answers()), 1)
                next(item for item in app.multiselect if item.label == "Saved answers").set_value(
                    [list_answers()[0]["id"]])
                next(item for item in app.button if item.label == "Preview pointwise requests").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any(item.label == "Confirm live pointwise requests" for item in app.button))
                self.assertEqual(len(list_attempts()), 0)
                judge_api.assert_not_called()
                generation_api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
