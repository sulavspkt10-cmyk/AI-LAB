"""Offline cross-encoder contracts and failure handling."""
import unittest
from unittest.mock import Mock, patch
import tempfile

from reranker import RerankerError, load_reranker, rank_candidates
from retrieval import Hit


class RerankerTests(unittest.TestCase):
    def setUp(self):
        self.hits = [Hit("a", 2, "one.pdf", 3, "first", .9),
                     Hit("b", 4, "two.txt", None, "second", .1)]
        self.model = Mock()
        self.model.predict.return_value = [-2., 7.]

    def test_order_metadata_and_late_filter(self):
        result = rank_candidates("question", self.hits, 1, True, model_loader=lambda: self.model)
        self.assertIs(result.hits[0], self.hits[1])
        self.assertEqual([r.original_rank for r in result.scores], [2, 1])
        self.assertEqual(result.scores[0].score, 7.)
        self.assertEqual(self.model.predict.call_args.args[0],
                         [("question", "first"), ("question", "second")])
        filtered = rank_candidates("q", self.hits, 1, True, .5, model_loader=lambda: self.model)
        self.assertEqual(filtered.hits, self.hits[:1])
        self.assertGreaterEqual(result.elapsed_seconds, 0)

    def test_disabled_empty_and_ties(self):
        loader = Mock()
        self.assertEqual(rank_candidates("q", [], 2, True, model_loader=loader).hits, [])
        self.assertEqual(rank_candidates("q", self.hits, 1, False, model_loader=loader).hits,
                         self.hits[:1])
        loader.assert_not_called()
        self.model.predict.return_value = [1., 1.]
        self.assertEqual(rank_candidates("q", self.hits, 2, True,
                                        model_loader=lambda: self.model).hits, self.hits)

    def test_failures_and_invalid_scores(self):
        with self.assertRaises(RerankerError):
            rank_candidates("q", self.hits, 2, True,
                            model_loader=Mock(side_effect=OSError("offline")))
        for values in ([float("nan"), 0], [1]):
            self.model.predict.return_value = values
            with self.assertRaises(RerankerError):
                rank_candidates("q", self.hits, 2, True, model_loader=lambda: self.model)

    def test_cached_loader_and_retry_after_failure(self):
        load_reranker.cache_clear()
        self.addCleanup(load_reranker.cache_clear)
        with tempfile.TemporaryDirectory() as folder:
            with patch("reranker.model_cache_dir", return_value=__import__("pathlib").Path(folder)),                  patch("huggingface_hub.snapshot_download", side_effect=OSError("offline")):
                with self.assertRaisesRegex(RerankerError, "offline"):
                    load_reranker()
            with patch("reranker.model_cache_dir", return_value=__import__("pathlib").Path(folder)),                  patch("huggingface_hub.snapshot_download", return_value=folder),                  patch("sentence_transformers.CrossEncoder", return_value=self.model) as constructor:
                self.assertIs(load_reranker(), load_reranker())
                constructor.assert_called_once_with(folder, device="cpu", local_files_only=True, max_length=512)
