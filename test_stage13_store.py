"""Stage 13 persistence without touching the user's SQLite file or prior records."""

from pathlib import Path
import json
from hashlib import sha256
import tempfile
import unittest
from unittest.mock import patch

from database import get_rag_benchmark_results, list_rag_benchmarks, save_rag_benchmark
from llm_judge import JudgeAttempt
from stage13_store import (create_run, list_answers, list_attempts, list_human_labels,
                           reviewed_reference, save_answer, save_attempt, save_human_label,
                           save_reference, set_answer_partition)


class StoreTests(unittest.TestCase):
    def test_additive_tables_reference_review_and_failed_attempts(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "os.environ", AI_LAB_DB_PATH=str(Path(folder) / "test.db")):
            old = dict(id="historical", timestamp="2020", config=dict(metric_version=4),
                       summary=dict(precision=0.5), results=[dict(old=True)])
            save_rag_benchmark(old)
            snapshot = dict(question="Where?", evidence=[dict(id="S1", text="Here.")])
            digest = sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            answer_id = save_answer("q1", "Where?", "Here. [S1]", snapshot, digest,
                                    generation_model="model-a", partition="calibration")
            old_identity = json.dumps(["q1", "Here. [S1]", digest, "model-a", {}],
                                      sort_keys=True, ensure_ascii=False)
            self.assertEqual(answer_id, sha256(old_identity.encode("utf-8")).hexdigest())
            self.assertEqual(answer_id, save_answer("q1", "Where?", "Here. [S1]", snapshot,
                                                    digest, generation_model="model-a",
                                                    partition="calibration"))
            self.assertEqual(len(list_answers()), 1)
            save_reference("q1", "Where?", "Draft answer", "calibration", "draft")
            self.assertIsNone(reviewed_reference("q1", "calibration"))
            save_reference("q1", "Where?", "Here.", "calibration", "reviewed",
                           reviewer="reviewer")
            self.assertEqual(reviewed_reference("q1", "calibration")["answer"], "Here.")
            self.assertIsNone(reviewed_reference("q1", "heldout"))
            label_id = save_human_label(answer_id, "faithfulness", "reviewer", "pass",
                                        score=1, explanation="Supported.", state="reviewed")
            self.assertEqual(len(list_human_labels()), 1)
            self.assertEqual(list_human_labels()[0]["id"], label_id)
            run_id = create_run(dict(method="pointwise", partition="calibration"))
            attempt = JudgeAttempt("invalid_response", "pointwise", "faithfulness", None,
                                   "Malformed JSON", "prompt", "model-b", 0.1, 1, 0, 0,
                                   20, 10, 30)
            save_attempt(run_id, [answer_id], attempt, partition="calibration",
                         evidence_hash=digest)
            self.assertEqual(list_attempts(run_id)[0]["status"], "invalid_response")
            self.assertEqual(list_attempts(run_id)[0]["evidence_hash"], digest)
            self.assertIsNone(list_attempts(run_id)[0]["result"])
            set_answer_partition(answer_id, "heldout")
            self.assertEqual(list_answers()[0]["partition"], "heldout")
            self.assertEqual(get_rag_benchmark_results("historical"), [dict(old=True)])
            self.assertEqual(list_rag_benchmarks()[0]["config"]["metric_version"], 4)


if __name__ == "__main__":
    unittest.main()
