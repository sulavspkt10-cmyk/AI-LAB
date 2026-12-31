"""Offline controls for order, verbosity, self-preference and repeatability."""

import unittest

from judge_benchmark import (pair_orders, position_summary, reliability_summary,
                             self_preference_summary, verbosity_summary)


def outcome(order, winner):
    return dict(status="success", presentation_order=list(order),
                result=dict(winner_id=winner), judge_model="judge-a", criterion="completeness",
                answer_ids=list(order))


class BiasTests(unittest.TestCase):
    def test_unique_counterbalanced_pairs_and_position_ties(self):
        self.assertEqual(pair_orders(["a", "b", "c"]),
                         [("a", "b"), ("b", "a"), ("a", "c"), ("c", "a"),
                          ("b", "c"), ("c", "b")])
        rows = [outcome(("a", "b"), "a"), outcome(("b", "a"), "a")]
        summary = position_summary(rows)
        self.assertEqual(summary["decision_consistency"], 1)
        self.assertEqual(summary["first_position_preference"], 0.5)
        inconsistent = position_summary([outcome(("a", "b"), "a"),
                                         outcome(("b", "a"), "b")])
        self.assertEqual(inconsistent["inconsistent_pairs"], 1)
        tied = position_summary([outcome(("a", "b"), None),
                                 outcome(("b", "a"), None)])
        self.assertEqual(tied["tie_decisions"], 2)

    def test_verbosity_requires_reviewed_equivalence_and_both_orders(self):
        rows = [outcome(("short", "long"), "long"),
                outcome(("long", "short"), "long")]
        with self.assertRaises(ValueError):
            verbosity_summary(rows, "short", "long", equivalent_reviewed=False)
        self.assertEqual(verbosity_summary(rows, "short", "long",
                                           equivalent_reviewed=True)["long_preference"], 1)

    def test_self_preference_controls_and_reliability(self):
        with self.assertRaises(ValueError):
            self_preference_summary([], {"a": "model-a"}, judge_models=["model-a"])
        summary = self_preference_summary([dict(outcome(("a", "b"), "a"), judge_model="model-a")],
                                          {"a": "model-a", "b": "model-b"},
                                          judge_models=["model-a", "model-b"])
        self.assertEqual(summary["by_judge"]["model-a"]["own"], 1)
        rows = [dict(status="success", judge_model="j", criterion="faithfulness",
                     answer_ids=["a"], presentation_order=["a"], result=dict(score=0.4, label="fail")),
                dict(status="success", judge_model="j", criterion="faithfulness",
                     answer_ids=["a"], presentation_order=["a"], result=dict(score=0.6, label="pass"))]
        self.assertEqual(reliability_summary(rows)["repeated_inputs"], 1)
        self.assertAlmostEqual(reliability_summary(rows)["mean_score_sd"], 0.1)
        self.assertEqual(reliability_summary(rows)["unanimous_label_rate"], 0)


if __name__ == "__main__":
    unittest.main()
