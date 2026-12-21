"""Offline tests for manual scoring, comparison, and page navigation."""

import unittest
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from evaluation import score_manual
from inference import InferenceError, InferenceResult
from manual_comparison import compare_two_models
from model_config import MODELS


MODELS_PAIR = list(MODELS)[:2]


def response(model):
    return InferenceResult(model, {}, {}, f"Answer from {model}", 200, 0.3,
                           4, 6, 10, "stop")


class ManualTests(unittest.TestCase):
    def test_scoring_modes_and_validation(self):
        ratings = {"Accuracy": 5, "Relevance": 3}
        unweighted = score_manual(ratings, list(ratings))
        self.assertEqual(unweighted["percentage"], 80)
        self.assertEqual(unweighted["contributions"], {"Accuracy": 50, "Relevance": 30})
        weighted = score_manual(ratings, list(ratings),
                                {"Accuracy": 75, "Relevance": 25})
        self.assertEqual(weighted["percentage"], 90)
        self.assertEqual(weighted["contributions"], {"Accuracy": 75, "Relevance": 15})
        for bad_ratings, criteria, weights in (
            ({}, [], None), ({"Accuracy": 0}, ["Accuracy"], None),
            ({"Accuracy": 6}, ["Accuracy"], None),
            ({"Accuracy": 5}, ["Accuracy"], {"Accuracy": 99}),
            ({"Accuracy": 5}, ["Accuracy"], {"Accuracy": 100, "Creativity": 0}),
        ):
            with self.subTest(criteria=criteria, weights=weights), self.assertRaises(ValueError):
                score_manual(bad_ratings, criteria, weights)

    def test_comparison_and_failures(self):
        request = Mock(side_effect=[response(MODELS_PAIR[0]), response(MODELS_PAIR[1])])
        outcomes = compare_two_models("Explain DNS", MODELS_PAIR, temperature=0.4,
                                      top_p=0.9, max_output_tokens=128, request=request,
                                      spacing_seconds=0)
        self.assertEqual(request.call_count, 2)
        self.assertEqual([call.kwargs["prompt"] for call in request.call_args_list],
                         ["Explain DNS", "Explain DNS"])
        self.assertEqual([call.kwargs["temperature"] for call in request.call_args_list],
                         [0.4, 0.4])
        self.assertTrue(all(row["status"] == "success" for row in outcomes.values()))
        request.reset_mock(side_effect=True)
        request.side_effect = [InferenceError("Network failed", latency_seconds=0.7),
                               response(MODELS_PAIR[1])]
        outcomes = compare_two_models("Explain DNS", MODELS_PAIR, temperature=0.4,
                                      top_p=0.9, max_output_tokens=128, request=request,
                                      spacing_seconds=0)
        self.assertEqual(outcomes[MODELS_PAIR[0]]["status"], "failed_request")
        self.assertEqual(outcomes[MODELS_PAIR[0]]["latency_seconds"], 0.7)
        self.assertEqual(outcomes[MODELS_PAIR[1]]["status"], "success")
        request.reset_mock(side_effect=True)
        request.side_effect = InferenceError("Rate limited", status_code=429)
        outcomes = compare_two_models("Explain DNS", MODELS_PAIR, temperature=0.4,
                                      top_p=0.9, max_output_tokens=128, request=request,
                                      spacing_seconds=0)
        self.assertEqual(request.call_count, 1)
        self.assertEqual(outcomes[MODELS_PAIR[1]]["status"], "not_attempted")
        for models in ([MODELS_PAIR[0], MODELS_PAIR[0]], [MODELS_PAIR[0], "invalid"]):
            with self.assertRaises(ValueError):
                compare_two_models("Prompt", models, temperature=0.4,
                                   top_p=0.9, max_output_tokens=128, request=request)

    def test_manual_page_save_and_session_navigation(self):
        path = str(Path(__file__).with_name("app.py"))
        outcomes = {model: {"status": "success", "result": response(model),
                            "error": None, "http_status": 200} for model in MODELS_PAIR}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(
            os.environ, {"AI_LAB_DB_PATH": str(Path(temporary) / "ai_lab.db")}
        ), patch("manual_comparison.compare_two_models", return_value=outcomes) as mocked:
            app = AppTest.from_file(path, default_timeout=15).run().switch_page("lab_pages/manual.py").run()
            self.assertFalse(app.exception)
            app.text_area[0].set_value("Explain DNS").run()
            self.assertEqual(mocked.call_count, 0)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(mocked.call_count, 1)
            self.assertEqual(len(app.session_state.manual_history), 1)
            self.assertEqual(len(app.session_state.experiments), 0)
            self.assertEqual(len(app.session_state.benchmark_history), 0)
            # Select one criterion and rate both responses independently.
            app.multiselect[0].set_value(["Accuracy"]).run()
            ratings = [item for item in app.selectbox if item.label == "Accuracy (1–5)"]
            self.assertEqual(len(ratings), 2)
            ratings[0].set_value(5).run()
            ratings = [item for item in app.selectbox if item.label == "Accuracy (1–5)"]
            ratings[1].set_value(3).run()
            for button in [item for item in app.button if item.label == "Save evaluation"]:
                button.click().run()
            saved = app.session_state.manual_history[0]["evaluations"]
            self.assertEqual(saved[MODELS_PAIR[0]]["score"]["percentage"], 100)
            self.assertEqual(saved[MODELS_PAIR[1]]["score"]["percentage"], 60)
            app.radio[0].set_value("Weighted").run()
            self.assertEqual(app.session_state.manual_history[0]["evaluations"][MODELS_PAIR[0]]["score"]["mode"], "unweighted")
            app.number_input[1].set_value(100.0).run()
            next(button for button in app.button if button.label == "Save evaluation").click().run()
            saved = app.session_state.manual_history[0]["evaluations"]
            self.assertEqual(saved[MODELS_PAIR[0]]["score"]["mode"], "weighted")
            self.assertEqual(saved[MODELS_PAIR[0]]["score"]["contributions"]["Accuracy"], 100)
            app.text_area[1].set_value("Clear explanation").run()
            app.switch_page("lab_pages/history.py").run()
            self.assertFalse(app.exception)
            app.switch_page("lab_pages/manual.py").run()
            self.assertEqual(app.text_area[0].value, "Explain DNS")
            self.assertEqual(app.text_area[1].value, "Clear explanation")
            self.assertEqual(app.multiselect[0].value, ["Accuracy"])
            self.assertEqual(app.radio[0].value, "Weighted")
            self.assertEqual(mocked.call_count, 1)
            other = AppTest.from_file(path, default_timeout=15).run().switch_page("lab_pages/manual.py").run()
            self.assertEqual(len(other.session_state.manual_history), 1)


if __name__ == "__main__":
    unittest.main()
