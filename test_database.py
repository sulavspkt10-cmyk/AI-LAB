"""SQLite tests use a new temporary file and never call Groq."""

import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from database import (connect, delete_record, filter_history, get_benchmark_results,
                      get_benchmarks, get_experiments, get_manual_runs,
                      initialize_database, save_benchmark, save_experiment,
                      save_manual_evaluation, save_manual_run)
from inference import InferenceResult
from model_config import DEFAULT_MODEL, MODELS


OTHER_MODEL = list(MODELS)[1]


def inference_result(model=DEFAULT_MODEL, tokens=None):
    return InferenceResult(
        model=model,
        request_payload={"model": model, "messages": [{"role": "user", "content": "Hello"}],
                         "temperature": 0.4, "top_p": 0.9, "max_completion_tokens": 64},
        raw_response={"choices": [{"message": {"content": "World"}}]},
        answer="World", status_code=200, latency_seconds=0.25,
        input_tokens=None, output_tokens=None, total_tokens=tokens,
        finish_reason="stop",
    )


def experiment():
    return {"id": "exp-1", "timestamp": "2026-12-17T00:00:00+00:00",
            "result": inference_result()}


def benchmark(status="success"):
    return {
        "id": "bench-1", "timestamp": "2026-12-17T00:00:00+00:00",
        "dataset": "questions.json", "models": [DEFAULT_MODEL],
        "parameters": {"temperature": 0.0, "top_p": 1.0, "max_output_tokens": 64},
        "summary": {"accuracy": 1.0, "total_tokens": None},
        "by_model": {DEFAULT_MODEL: {"accuracy": 1.0}}, "stop_reason": None,
        "results": [{"model": DEFAULT_MODEL, "question_id": "math-001",
                     "category": "Mathematics", "prompt": "What is 7 times 8?",
                     "expected_answer": "56", "evaluation_method": "exact_match",
                     "status": status, "generated_answer": "56" if status == "success" else None,
                     "correct": True if status == "success" else None,
                     "error": None, "http_status": 200 if status == "success" else None,
                     "latency_seconds": 0.1 if status == "success" else None,
                     "input_tokens": None, "output_tokens": None, "total_tokens": None}],
    }


def manual_run():
    first = inference_result()
    return {
        "id": "manual-1", "timestamp": "2026-12-17T00:00:00+00:00",
        "prompt": "Hello", "models": [DEFAULT_MODEL, OTHER_MODEL],
        "parameters": {"temperature": 0.4, "top_p": 0.9, "max_output_tokens": 64},
        "outcomes": {
            DEFAULT_MODEL: {"status": "success", "result": first,
                            "error": None, "http_status": 200},
            OTHER_MODEL: {"status": "failed_request", "result": None,
                          "error": "Network failed", "http_status": None,
                          "latency_seconds": 0.7},
        }, "evaluations": {},
    }


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(self.temporary) / "nested" / "ai_lab.db"
        self.enterContext(patch.dict(os.environ, {
            "AI_LAB_DB_PATH": str(self.path), "GROQ_API_KEY": "secret-for-test",
        }))
        initialize_database()

    def test_initialization_foreign_keys_and_no_overwrite(self):
        self.assertTrue(self.path.exists())
        with connect() as connection:
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            names = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'")}
            self.assertTrue({"experiments", "benchmarks", "benchmark_results",
                             "manual_runs", "manual_responses", "manual_evaluations"} <= names)
        connection.close()
        save_experiment(experiment())
        initialize_database()
        self.assertEqual(len(get_experiments()), 1)
        with connect() as connection:
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute("INSERT INTO benchmark_results (benchmark_id, ordinal, model, question_id, category, prompt, expected_answer, evaluation_method, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   ("missing", 0, DEFAULT_MODEL, "q", "Math", "?", "x", "exact_match", "success"))
        connection.close()

    def test_experiment_crud_null_filter_and_redaction(self):
        item = experiment()
        item["result"].raw_response["note"] = "secret-for-test"
        self.assertTrue(save_experiment(item))
        self.assertFalse(save_experiment(item))
        rows = get_experiments()
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0]["result"].total_tokens)
        self.assertEqual(rows[0]["result"].raw_response["note"], "[REDACTED]")
        self.assertEqual(len(filter_history("experiments", model=DEFAULT_MODEL, query="Hello")), 1)
        self.assertEqual(filter_history("experiments", query="' OR 1=1 --"), [])
        self.assertEqual(filter_history("experiments", model=OTHER_MODEL), [])
        self.assertTrue(delete_record("experiments", item["id"]))
        self.assertFalse(delete_record("experiments", item["id"]))
        self.assertEqual(get_experiments(), [])
        invalid = experiment()
        invalid["id"] = "bad-exp"
        invalid["result"].request_payload["temperature"] = 3.0
        with self.assertRaises(sqlite3.IntegrityError):
            save_experiment(invalid)
        self.assertEqual(get_experiments(), [])

    def test_benchmark_transaction_joins_and_cascade(self):
        bad = benchmark(status="invalid")
        with self.assertRaises(sqlite3.IntegrityError):
            save_benchmark(bad)
        self.assertEqual(get_benchmarks(), [])  # Parent insert rolled back too.
        good = benchmark()
        self.assertTrue(save_benchmark(good))
        self.assertFalse(save_benchmark(good))
        self.assertEqual(len(get_benchmark_results(good["id"])), 1)
        self.assertEqual(get_benchmark_results(good["id"], OTHER_MODEL), [])
        loaded = get_benchmarks()[0]
        self.assertEqual(loaded["results"][0]["correct"], True)
        self.assertIsNone(loaded["results"][0]["total_tokens"])
        self.assertEqual(len(filter_history("benchmarks", model=DEFAULT_MODEL)), 1)
        self.assertEqual(filter_history("benchmarks", model=OTHER_MODEL), [])
        self.assertTrue(delete_record("benchmarks", good["id"]))
        self.assertEqual(get_benchmark_results(good["id"]), [])

    def test_manual_evaluation_join_update_and_cascade(self):
        invalid_run = manual_run()
        invalid_run["id"] = "bad-manual"
        invalid_run["outcomes"][OTHER_MODEL]["status"] = "invalid"
        with self.assertRaises(sqlite3.IntegrityError):
            save_manual_run(invalid_run)
        self.assertEqual(get_manual_runs(), [])
        run = manual_run()
        self.assertTrue(save_manual_run(run))
        self.assertFalse(save_manual_run(run))
        loaded = get_manual_runs()[0]
        self.assertEqual(loaded["outcomes"][OTHER_MODEL]["status"], "failed_request")
        self.assertEqual(loaded["outcomes"][OTHER_MODEL]["latency_seconds"], 0.7)
        self.assertEqual(loaded["evaluations"], {})  # LEFT JOIN keeps unrated responses.
        evaluation = {"criteria": ["Accuracy", "Relevance"],
                      "ratings": {"Accuracy": 5, "Relevance": 3},
                      "score": {"mode": "weighted", "weights": {"Accuracy": 75, "Relevance": 25}},
                      "comment": "Clear answer secret-for-test"}
        score = save_manual_evaluation(run["id"], DEFAULT_MODEL, evaluation)
        self.assertEqual(score["percentage"], 90)
        loaded = get_manual_runs()[0]
        self.assertEqual(loaded["evaluations"][DEFAULT_MODEL]["comment"],
                         "Clear answer [REDACTED]")
        self.assertEqual(loaded["evaluations"][DEFAULT_MODEL]["score"]["percentage"], 90)
        evaluation["ratings"]["Relevance"] = 5
        save_manual_evaluation(run["id"], DEFAULT_MODEL, evaluation)
        self.assertEqual(get_manual_runs()[0]["evaluations"][DEFAULT_MODEL]["score"]["percentage"], 100)
        with self.assertRaises(ValueError):
            save_manual_evaluation(run["id"], OTHER_MODEL, evaluation)
        self.assertEqual(len(filter_history("manual", model=DEFAULT_MODEL, query="Hello")), 1)
        self.assertTrue(delete_record("manual", run["id"]))
        with connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM manual_responses").fetchone()[0], 0)
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM manual_evaluations").fetchone()[0], 0)
        connection.close()

    def test_existing_session_entry_is_migrated_once(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
        app.session_state["experiments"] = [experiment()]
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual(len(get_experiments()), 1)
        app.run()
        self.assertEqual(len(get_experiments()), 1)


if __name__ == "__main__":
    unittest.main()
