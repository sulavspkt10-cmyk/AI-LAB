"""Hand-computed agreement, classification and partition-isolation checks."""

import unittest

from meta_evaluation import (binary_from_score, classification_metrics, compare_saved,
                             inter_judge_agreement)


class MetaEvaluationTests(unittest.TestCase):
    def test_confusion_accuracy_precision_recall_f1_kappa(self):
        # TP=2, FP=1, FN=1, TN=2. Both marginals are 3/6 positive.
        pairs = [("unfaithful", "unfaithful"), ("unfaithful", "unfaithful"),
                 ("unfaithful", "faithful"), ("faithful", "unfaithful"),
                 ("faithful", "faithful"), ("faithful", "faithful")]
        result = classification_metrics(pairs)
        self.assertEqual(result["confusion_matrix"], dict(TP=2, FP=1, FN=1, TN=2))
        self.assertAlmostEqual(result["observed_agreement"], 4/6)
        self.assertEqual(result["expected_agreement"], 0.5)
        self.assertAlmostEqual(result["cohen_kappa"], 1/3)
        self.assertAlmostEqual(result["accuracy"], 4/6)
        self.assertAlmostEqual(result["precision"], 2/3)
        self.assertAlmostEqual(result["recall"], 2/3)
        self.assertAlmostEqual(result["f1"], 2/3)

    def test_undefined_metrics_are_null(self):
        empty = classification_metrics([])
        self.assertIsNone(empty["accuracy"])
        self.assertIsNone(empty["confusion_matrix"])
        all_negative = classification_metrics([("faithful", "faithful")])
        self.assertIsNone(all_negative["cohen_kappa"])
        self.assertIsNone(all_negative["precision"])
        self.assertIsNone(all_negative["recall"])
        self.assertIsNone(all_negative["f1"])

    def test_threshold_and_matching_exclusions(self):
        self.assertEqual(binary_from_score(0.49, "faithfulness", 0.5), "unfaithful")
        self.assertEqual(binary_from_score(0.5, "faithfulness", 0.5), "faithful")
        answers = [dict(id="a", partition="heldout", evidence_hash="h1"),
                   dict(id="b", partition="calibration", evidence_hash="h2")]
        humans = [dict(answer_id="a", criterion="faithfulness", state="reviewed", evaluator="h1",
                       binary_label="fail"),
                  dict(answer_id="b", criterion="faithfulness", state="reviewed", evaluator="h1",
                       binary_label="pass")]
        attempts = [dict(answer_ids=["a"], method="pointwise", criterion="faithfulness",
                         judge_model="m", status="success", partition="heldout",
                         evidence_hash="h1", result=dict(score=0.2)),
                    dict(answer_ids=["b"], method="pointwise", criterion="faithfulness",
                         judge_model="m", status="success", partition="calibration",
                         evidence_hash="h2", result=dict(score=0.9)),
                    dict(answer_ids=["a"], method="pointwise", criterion="faithfulness",
                         judge_model="m", status="failed_request", partition="heldout",
                         evidence_hash="h1", result=None)]
        result = compare_saved(answers, humans, attempts, judge_model="m")
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["matched_answer_ids"], ["a"])
        self.assertEqual(result["failed_evaluations"], 1)
        self.assertGreaterEqual(result["excluded_records"], 2)
        second = dict(humans[0], evaluator="h2")
        ambiguous = compare_saved(answers, humans + [second], attempts, judge_model="m")
        self.assertEqual(ambiguous["ambiguous_human_labels"], 1)
        self.assertEqual(ambiguous["n"], 0)
        chosen = compare_saved(answers, humans + [second], attempts, judge_model="m",
                               evaluator="h1")
        self.assertEqual(chosen["n"], 1)

    def test_inter_judge_is_agreement_not_accuracy(self):
        result = inter_judge_agreement({"a": "unfaithful"}, {"a": "faithful", "b": "faithful"})
        self.assertEqual(result["comparison"], "inter_judge_agreement")
        self.assertEqual(result["missing_from_a"], 1)
        self.assertEqual(result["accuracy"], 0)


if __name__ == "__main__":
    unittest.main()
