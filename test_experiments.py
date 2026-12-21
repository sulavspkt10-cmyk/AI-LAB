"""Offline regression tests. The HTTP transport is replaced for every app run."""

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from requests import Response
from requests.exceptions import ConnectionError, Timeout
from streamlit.testing.v1 import AppTest

from inference import DEFAULT_MODEL, InferenceError, generate_response
from model_config import MODELS
from rendering import response_markdown


def http_response(body, status=200):
    response = Response()
    response.status_code = status
    response.encoding = "utf-8"
    response._content = json.dumps(body).encode()
    return response


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {
            "GROQ_API_KEY": "offline-only-key",
            "AI_LAB_DB_PATH": str(Path(temporary) / "ai_lab.db"),
        }))
        self.post = self.enterContext(patch("inference.requests.post"))
        self.body = {
            "choices": [{"message": {"content": r"Example \(x^2\)"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
        }
        self.post.return_value = http_response(self.body)

    def generate(self, **changes):
        settings = dict(prompt="Example", model=DEFAULT_MODEL, temperature=0.7,
                        top_p=0.95, top_k=None, max_output_tokens=256)
        return generate_response(**(settings | changes))

    def app(self):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15).run()
        self.assertFalse(app.exception)
        return app.switch_page("lab_pages/playground.py").run()

    def test_request_and_model_limits(self):
        for model, config in MODELS.items():
            with self.subTest(model=model):
                limit = config["max_completion_tokens"]
                result = self.generate(model=model, max_output_tokens=limit)
                payload = self.post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["max_completion_tokens"], limit)
                self.assertNotIn("top_k", payload)
                self.assertNotIn("offline-only-key", repr(result))
                self.post.reset_mock()
                with self.assertRaises(InferenceError):
                    self.generate(model=model, max_output_tokens=limit + 1)
                self.post.assert_not_called()

    def test_rejected_inputs(self):
        for changes in ({"model": "unknown"}, {"prompt": " "}, {"top_k": 40},
                        {"temperature": 3}, {"top_p": -1}, {"max_output_tokens": 0},
                        {"prompt": "offline-only-key"}):
            with self.subTest(changes=changes), self.assertRaises(InferenceError):
                self.generate(**changes)
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), self.assertRaises(InferenceError):
            self.generate()
        self.post.assert_not_called()

    def test_provider_failures_and_redaction(self):
        for status in (400, 401, 402, 403, 404, 422, 429, 498, 500):
            self.post.return_value = http_response({"error": {"message": "offline-only-key"}}, status)
            with self.assertRaises(InferenceError) as caught:
                self.generate()
            self.assertEqual(caught.exception.status_code, status)
            self.assertNotIn("offline-only-key", str(caught.exception))
            self.assertNotIn("offline-only-key", repr(caught.exception.raw_response))
        for body in ({}, {"choices": [None]}, {"choices": [{"message": {}}]}):
            self.post.return_value = http_response(body)
            with self.assertRaises(InferenceError):
                self.generate()
        self.post.return_value._content = b"non-JSON offline-only-key"
        with self.assertRaises(InferenceError) as caught:
            self.generate()
        self.assertEqual(caught.exception.raw_response, "non-JSON [REDACTED]")
        for failure in (Timeout(), ConnectionError()):
            self.post.side_effect = failure
            with self.assertRaises(InferenceError):
                self.generate()

    def test_history_flow(self):
        app = self.app()
        app.button[0].click().run()
        self.assertTrue(app.error)
        app.text_area[0].set_value("First prompt").run()
        app.slider[0].set_value(0.4).run()
        self.post.assert_not_called()
        app.button[0].click().run()
        history = app.session_state.experiments
        first = history[0]
        self.assertEqual(UUID(first["id"]).version, 4)
        self.assertIsNotNone(datetime.fromisoformat(first["timestamp"]).tzinfo)
        saved = first["result"]
        self.assertEqual(saved.request_payload["temperature"], 0.4)
        self.assertEqual((saved.input_tokens, saved.output_tokens, saved.total_tokens), (4, 6, 10))
        self.assertEqual(saved.finish_reason, "stop")
        self.assertGreaterEqual(saved.latency_seconds, 0)

        qwen = "qwen/qwen3.8-27b"
        app.selectbox[0].set_value(qwen).run()
        self.assertEqual(app.number_input[0].max, MODELS[qwen]["max_completion_tokens"])
        app.text_area[0].set_value("Second prompt").run()
        self.assertEqual(self.post.call_count, 1)
        self.post.return_value = http_response({"choices": self.body["choices"]})
        app.button[0].click().run()
        app.button[0].click().run()
        self.assertEqual(self.post.call_count, 3)
        self.assertEqual(len({item["id"] for item in history}), 3)
        self.assertEqual(app.session_state.selected_experiment, history[-1]["id"])
        app.switch_page("lab_pages/history.py").run()
        app.selectbox[1].set_value(first["id"]).run()
        app.run()
        rendered = next(md for md in app.markdown if md.value == "Example $x^2$")
        self.assertFalse(rendered.proto.allow_html)
        self.assertIn("First prompt", [code.value for code in app.code])
        self.assertIn("Model: " + DEFAULT_MODEL, [line.value for line in app.text])
        self.assertEqual([m.value for m in app.metric[:2]], ["3", "10"])
        self.assertTrue(any("1 of 3" in c.value for c in app.caption))
        self.assertEqual(self.post.call_count, 3)

        app.switch_page("lab_pages/playground.py").run()
        self.post.return_value = http_response({"error": {"message": "rate limited"}}, 429)
        app.button[0].click().run()
        self.assertTrue(app.error)
        self.assertEqual(len(history), 3)
        other_session = self.app()
        self.assertEqual(len(other_session.session_state.experiments), 3)
        app.switch_page("lab_pages/history.py").run()
        app.button[0].click().run()
        app.button[1].click().run()  # Cancel
        self.assertEqual(len(history), 3)
        app.button[0].click().run()
        app.button[0].click().run()  # Confirm clear
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.experiments, [])
        self.assertEqual([m.value for m in app.metric], ["0", "0"])
        self.assertEqual(self.post.call_count, 4)

    def test_missing_or_invalid_usage(self):
        self.body["usage"] = {"total_tokens": "unknown"}
        self.post.return_value = http_response(self.body)
        app = self.app()
        app.text_area[0].set_value("Example").run()
        app.button[0].click().run()
        app.switch_page("lab_pages/history.py").run()
        self.assertEqual(app.metric[1].value, "Unavailable")
        self.assertIsNone(app.session_state.experiments[0]["result"].total_tokens)

    def test_math_and_code(self):
        example = "```python\n" + r"print('\[x\]')" + "\n```"
        self.assertEqual(response_markdown(example), example)
        self.assertEqual(response_markdown(r"`\(x\)`"), r"`\(x\)`")
        self.assertEqual(response_markdown(r"See \[ x^2 \]"), "See \n\n$$\nx^2\n$$\n\n")
        self.assertEqual(response_markdown("$$a+b$$").strip(), "$$\na+b\n$$")
        self.assertEqual(response_markdown("Costs $5 and $10"), "Costs $5 and $10")
