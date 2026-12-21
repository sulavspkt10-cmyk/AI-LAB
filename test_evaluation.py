"""Offline scoring, benchmark, and Streamlit regression tests."""

import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from comparison import benchmark_models
from evaluation import (calculate_accuracy, calculate_average_latency,
                        calculate_success_rate, calculate_token_consumption,
                        evaluate_answer, load_dataset, normalize_text)
from inference import InferenceError, InferenceResult
from model_config import DEFAULT_MODEL, MODELS


DATASET = Path(__file__).parent / "datasets" / "questions.json"


def response(answer, model=DEFAULT_MODEL, tokens=7):
    return InferenceResult(model, {}, {}, answer, 200, 0.2, None, None, tokens, "stop")


class EvaluationTests(unittest.TestCase):
    def test_dataset_and_matching(self):
        questions = load_dataset(DATASET)
        self.assertEqual(len(questions), 5)
        self.assertEqual(len({q["id"] for q in questions}), 5)
        self.assertTrue(evaluate_answer("56", "56", "exact_match"))
        self.assertFalse(evaluate_answer(" 56 ", "56", "exact_match"))
        self.assertTrue(evaluate_answer("  KATHMANDU!  ", "Kathmandu", "normalized_exact_match"))
        self.assertFalse(evaluate_answer("57", "56", "normalized_exact_match"))
        self.assertEqual(normalize_text(None), None)
        self.assertIsNone(evaluate_answer(None, "56", "exact_match"))
        with self.assertRaises(ValueError):
            benchmark_models(questions + [questions[0]], [DEFAULT_MODEL], spacing_seconds=0)

    def test_empty_and_missing_metrics(self):
        result = benchmark_models([], [DEFAULT_MODEL], spacing_seconds=0)
        self.assertEqual(result["summary"]["questions_attempted"], 0)
        self.assertIsNone(result["summary"]["accuracy"])
        self.assertIsNone(result["summary"]["success_rate"])
        self.assertIsNone(result["summary"]["total_tokens"])
        rows = [{"status": "success", "correct": True, "latency_seconds": 0.2, "total_tokens": 7},
                {"status": "success", "correct": False, "latency_seconds": 0.4, "total_tokens": None},
                {"status": "failed_request", "correct": None, "latency_seconds": 1.0, "total_tokens": None},
                {"status": "not_attempted", "correct": None}]
        self.assertEqual(calculate_accuracy(rows), 0.5)
        self.assertAlmostEqual(calculate_success_rate(rows), 2 / 3)
        self.assertAlmostEqual(calculate_average_latency(rows), 0.3)
        self.assertIsNone(calculate_token_consumption(rows))

    def test_multiple_models_and_failures(self):
        questions = load_dataset(DATASET)[:2]
        models = list(MODELS)[:2]
        answers = ["56", "Wrong", "Nope", "Kathmandu"]
        request = Mock(side_effect=[response(a) for a in answers])
        pause = Mock()
        progress = Mock()
        run = benchmark_models(questions, models, request=request, pause=pause,
                               progress=progress, spacing_seconds=2)
        self.assertEqual(request.call_count, 4)
        self.assertEqual(pause.call_count, 3)
        self.assertEqual(progress.call_count, 4)
        self.assertEqual(run["summary"]["correct_answers"], 2)
        self.assertEqual(run["summary"]["incorrect_answers"], 2)
        self.assertEqual(run["summary"]["accuracy"], 0.5)
        self.assertEqual(run["summary"]["success_rate"], 1.0)
        self.assertEqual(run["summary"]["total_tokens"], 28)
        self.assertEqual(len(run["by_model"]), 2)

        failed_request = Mock(side_effect=[response("56"), InferenceError("Network failed"),
                                           response("Nope"), response("Kathmandu", tokens=None)])
        run = benchmark_models(questions, models, request=failed_request, spacing_seconds=0)
        self.assertEqual(run["summary"]["failed_requests"], 1)
        self.assertEqual(run["summary"]["incorrect_answers"], 1)
        self.assertEqual(run["summary"]["accuracy"], 2 / 3)
        self.assertEqual(run["summary"]["success_rate"], 0.75)
        self.assertIsNone(run["summary"]["total_tokens"])
        self.assertIsNone(run["results"][1]["generated_answer"])
        self.assertIsNone(run["results"][1]["correct"])

    def test_rate_limit_stops_without_retry(self):
        questions = load_dataset(DATASET)
        request = Mock(side_effect=InferenceError("Rate limited", status_code=429))
        run = benchmark_models(questions, [DEFAULT_MODEL], request=request, spacing_seconds=0)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(run["summary"]["questions_attempted"], 1)
        self.assertEqual(run["summary"]["failed_requests"], 1)
        self.assertEqual(run["summary"]["not_attempted"], 4)
        self.assertIsNone(run["summary"]["accuracy"])
        self.assertEqual(run["summary"]["success_rate"], 0)
        self.assertEqual(run["results"][0]["http_status"], 429)

    def test_request_limit_blocks_calls(self):
        questions = load_dataset(DATASET) + [
            {**load_dataset(DATASET)[0], "id": f"extra-{number}"}
            for number in range(1, 12)
        ]
        request = Mock()
        with self.assertRaises(ValueError):
            benchmark_models(questions, [DEFAULT_MODEL], request=request)
        request.assert_not_called()

    def test_persistence_and_no_rerun_execution(self):
        def run_fast(questions, models, progress=None):
            answers = {q["id"]: q["expected_answer"] for q in questions}
            def request(**kwargs):
                question = next(q for q in questions if q["prompt"] == kwargs["prompt"])
                return response(answers[question["id"]], kwargs["model"])
            return benchmark_models(questions, models, request=request,
                                    progress=progress, spacing_seconds=0)

        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {"AI_LAB_DB_PATH": str(Path(temporary) / "ai_lab.db")}
        ), patch("comparison.benchmark_models", side_effect=run_fast) as mocked:
            path = str(Path(__file__).with_name("app.py"))
            first = AppTest.from_file(path).run().switch_page("lab_pages/benchmarking.py").run()
            self.assertEqual(len(first.session_state.benchmark_history), 0)
            self.assertEqual(mocked.call_count, 0)
            start = next(button for button in first.button if button.label == "Start Benchmark")
            first = start.click().run()
            self.assertFalse(first.exception)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(len(first.session_state.benchmark_history), 1)
            self.assertEqual(len(first.session_state.experiments), 0)
            first.run()
            self.assertEqual(mocked.call_count, 1)
            second = AppTest.from_file(path).run().switch_page("lab_pages/benchmarking.py").run()
            self.assertEqual(len(second.session_state.benchmark_history), 1)
            self.assertEqual(mocked.call_count, 1)
            second.switch_page("lab_pages/history.py").run()
            next(button for button in second.button if button.label == "Delete selected record").click().run()
            self.assertEqual(len(second.session_state.benchmark_history), 1)
            next(button for button in second.button if button.label == "Confirm delete").click().run()
            second.switch_page("lab_pages/benchmarking.py").run()
            self.assertEqual(len(second.session_state.benchmark_history), 0)
            self.assertEqual(mocked.call_count, 1)


if __name__ == "__main__":
    unittest.main()
