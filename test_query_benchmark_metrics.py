"""Offline contracts for query benchmark final-result metrics."""

import unittest

from hybrid_retrieval import fuse_ranked_lists
from query_benchmark import deduplicate_hits, evaluate_rows
from rag_evaluation import score_ranking
from retrieval import Hit


def hit(key):
    return Hit(key, 1, "fixture.txt", None, key, 0.8)


def row(hits, relevant, k=3):
    final_ids = [item.record_id for item in deduplicate_hits(hits)[:k]]
    scores = score_ranking(final_ids, relevant, k)
    return dict(scores, returned_precision=(len(set(final_ids) & set(relevant)) / len(final_ids)
                                            if final_ids else None),
                candidate_recall=(len(set(final_ids) & set(relevant)) / len(relevant)
                                  if relevant else None),
                processing_ms=0, retrieval_ms=1, end_to_end_ms=1,
                api_requests=0, processing_tokens=None)


class QueryBenchmarkMetricTests(unittest.TestCase):
    def test_fewer_than_k_and_exactly_k(self):
        short = row([hit("a"), hit("miss")], {"a"})
        self.assertAlmostEqual(short["precision"], 1 / 3)
        self.assertEqual(short["returned_precision"], 0.5)
        full = row([hit("a"), hit("b"), hit("miss")], {"a", "b"})
        self.assertAlmostEqual(full["precision"], 2 / 3)
        self.assertAlmostEqual(full["returned_precision"], 2 / 3)

    def test_zero_results_undefined_returned_precision(self):
        empty = row([], {"a"})
        full = row([hit("a")], {"a"})
        summary = evaluate_rows([empty, full])
        self.assertEqual(empty["precision"], 0)
        self.assertIsNone(empty["returned_precision"])
        self.assertEqual(summary["returned_precision"], 1)
        self.assertEqual(summary["returned_precision_denominator"], 1)

    def test_duplicate_chunks_use_one_final_record(self):
        final = deduplicate_hits([hit("a"), hit("a"), hit("miss")])
        self.assertEqual([item.record_id for item in final], ["a", "miss"])
        scores = row(final, {"a"})
        self.assertAlmostEqual(scores["precision"], 1 / 3)
        self.assertEqual(scores["returned_precision"], 0.5)

    def test_multi_query_fusion_deduplicates_before_both_metrics(self):
        fused, provenance = fuse_ranked_lists([[hit("a"), hit("miss")],
                                               [hit("a"), hit("b")]])
        self.assertEqual(len(fused), len({item.record_id for item in fused}))
        self.assertEqual(provenance["a"], [0, 1])
        scores = row(fused[:3], {"a", "b"})
        self.assertAlmostEqual(scores["precision"], 2 / 3)
        self.assertAlmostEqual(scores["returned_precision"], 2 / 3)

    def test_answerable_population_excludes_unanswerable_from_precision_means(self):
        answerable = row([hit("a"), hit("miss"), hit("other")], {"a"})
        unsupported = row([hit("a"), hit("miss"), hit("other")], set())
        summary = evaluate_rows([answerable, unsupported])
        self.assertAlmostEqual(summary["precision"], 1 / 3)
        self.assertAlmostEqual(summary["returned_precision"], 1 / 3)
        self.assertEqual(summary["returned_precision_denominator"], 1)
        self.assertEqual(summary["unsupported_rate"], 1)


if __name__ == "__main__":
    unittest.main()
