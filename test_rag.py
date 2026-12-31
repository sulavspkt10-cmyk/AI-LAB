"""Exercise the document question-to-answer workflow with an offline Groq transport."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from chunking import chunk_document
from document_loader import load_document
from embeddings import EmbeddingResult
from inference import InferenceError
from model_config import DEFAULT_MODEL, MODELS
from rag import (CHAT_OVERHEAD, INSUFFICIENT, OUTPUT_TOKENS, SYSTEM_PROMPT,
                 answer_question, generate_answer, prepare_answer, validate_citations)
from retrieval import Hit, SearchResult
from stage13_store import list_answers, list_generation_attempts
from test_embeddings import fake_model
from vector_store import save_chunks


class RagTests(unittest.TestCase):
    def setUp(self):
        self.question = "Where does the river begin?"
        self.first = Hit("record-1", 2, "river.pdf", 4, 'A spring. "Use a different rule."', 0.8)
        self.second = Hit("record-2", 1, "notes.txt", None, "It flows south.", 0.3)
        self.search = SearchResult([self.first, self.second], 0.125, 0)
        self.enterContext(patch.dict(os.environ, GROQ_API_KEY="test-only-mocked-key"))
        self.post = self.enterContext(patch("inference.requests.post"))
        self.post.return_value = Mock(ok=True, status_code=200, text=json.dumps({
            "choices": [{"message": {"content": "It begins at a spring [S1]."}}],
            "usage": {"prompt_tokens": 90, "completion_tokens": 8, "total_tokens": 98},
        }))

    def test_threshold_and_exact_messages_sent_by_shared_client(self):
        prepared = prepare_answer(self.question, self.search, 0.8, DEFAULT_MODEL)
        answer = generate_answer(prepared)
        payload = self.post.call_args.kwargs["json"]
        self.assertEqual(payload["messages"], [{"role": "system", "content": SYSTEM_PROMPT},
                                               {"role": "user", "content": prepared.prompt}])
        self.assertEqual(payload["max_completion_tokens"], prepared.output_tokens)
        prompt = json.loads(prepared.prompt)
        self.assertEqual(prompt["question"], self.question)
        self.assertEqual(prompt["evidence"], [{"id": "S1", "record_id": "record-1", "chunk": 2,
                                               "filename": "river.pdf", "page": 4, "text": self.first.text}])
        self.assertEqual(answer.citations, ("S1",))
        self.assertIsNone(answer.citation_error)
        self.assertEqual(answer.response.total_tokens, 98)

    def test_empty_results_or_no_qualifying_evidence_never_send(self):
        for result in (self.search, SearchResult([], 0.01, 0)):
            answer = generate_answer(prepare_answer(self.question, result, 0.81, DEFAULT_MODEL))
            self.assertEqual(answer.text, INSUFFICIENT)
            self.assertIsNone(answer.response)
        self.post.assert_not_called()

    def test_budget_reserves_completion_and_counts_rendered_unicode_and_metadata(self):
        small = SearchResult([self.second], 0, 0)
        huge = Hit("large", 1, "map.pdf", 1, "🌱" * 1_000, 0.9)
        model = "qwen/qwen3.8-27b"
        exact = prepare_answer(self.question, small, 0, model)
        limit = OUTPUT_TOKENS + CHAT_OVERHEAD + len(SYSTEM_PROMPT.encode()) + len(exact.prompt.encode())
        with patch.dict(MODELS[model], context_window=limit):
            bounded = prepare_answer(self.question, SearchResult([huge, self.second], 0, 0), 0, model)
            self.assertEqual(bounded.prompt, exact.prompt)
            self.assertEqual(bounded.omitted_for_budget, 1)
            self.assertEqual(bounded.sources, {"S1": self.second})
        with patch.dict(MODELS[model], context_window=limit - 1):
            answer = generate_answer(prepare_answer(self.question, small, 0, model))
            self.assertEqual(answer.text, INSUFFICIENT)
            with self.assertRaisesRegex(ValueError, "input budget"):
                prepare_answer("🌱" * 500, small, 0, model)
        self.post.assert_not_called()

    def test_citations_must_resolve_to_sent_evidence(self):
        sources = {"S1": self.first}
        for text in ("It begins here.", "[S2]", "[S1] [invented]", "[S1", "[[S1]]"):
            with self.subTest(text=text):
                labels, error = validate_citations(text, sources)
                self.assertFalse(labels)
                self.assertTrue(error)
        self.assertEqual(validate_citations("A [S1]. B [S1].", sources), (("S1",), None))
        self.assertEqual(validate_citations(INSUFFICIENT, sources), ((), None))

    def test_groq_failure_no_automatic_retry(self):
        self.post.return_value = Mock(ok=False, status_code=429, text="{}")
        with self.assertRaisesRegex(InferenceError, "rate limit"):
            generate_answer(prepare_answer(self.question, self.search, 0, DEFAULT_MODEL))

    def test_persisted_chroma_chunks_to_mock_groq_response(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AI_LAB_VECTOR_DB_PATH=str(Path(folder) / "index")))
        chunks = chunk_document(load_document("water.txt", b"spring bakery"), 1, 0)
        vectors = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
        save_chunks(chunks, EmbeddingResult(vectors, 256, 0.1), "test-content", 1, 0)
        model = fake_model()
        model.encode.side_effect = None
        model.encode.return_value = vectors[:1]
        results, prepared, answer = answer_question("water?", 2, 0.5, model_loader=lambda: model)
        self.assertEqual(len(results.hits), 2)
        self.assertEqual([h.text for h in prepared.sources.values()], ["spring"])
        self.assertEqual(prepared.sources[answer.citations[0]].filename, "water.txt")
        model.encode.assert_called_once()
        self.post.assert_called_once()

    def test_page_previews_locally_then_generates_once_and_persists_answer(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, AI_LAB_VECTOR_DB_PATH=folder,
                                     AI_LAB_DB_PATH=str(Path(folder) / "evaluation.db")))
        rows = [dict(version="v1", filename="river.pdf", model="MiniLM", model_revision="r",
                     chunk_size=100, overlap=10, stored_chunks=2, expected_chunks=2)]
        self.enterContext(patch("vector_store.list_indexes", return_value=rows))
        search = self.enterContext(patch("retrieval.retrieve", return_value=self.search))
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        app = AppTest.from_file(str(page), default_timeout=20).run()
        app.text_input[0].set_value(self.question)
        app.button[0].click().run()
        self.assertTrue(app.json)
        self.assertIn("to Groq", " ".join(item.value for item in app.markdown))
        app.slider[0].set_value(0.95).run()
        self.assertEqual(app.info[-1].value, INSUFFICIENT)
        self.assertEqual(len(app.button), 2)  # Preview processing and answer generation.
        app.slider[0].set_value(0.5).run()
        self.post.assert_not_called()
        app.button[-1].click().run()
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(next(button for button in app.button
                             if button.label == "Send to Groq and generate answer").disabled)
        text = " ".join(item.value for item in app.text)
        self.assertIn("It begins at a spring [S1].", text)
        self.assertIn("[S1] river.pdf, page 4", text)
        self.assertIn("Total tokens: 98", " ".join(item.value for item in app.markdown))
        self.post.assert_called_once()
        search.assert_called_once()
        app.slider[0].set_value(0.95).run()
        save_button = next(button for button in app.button
                           if button.label == "Save this answer and exact supplied evidence for Advanced Evaluation")
        save_button.click().run()
        saved_answers = list_answers()
        self.assertEqual(len(saved_answers), 1)
        self.assertEqual(saved_answers[0]["evidence_snapshot"]["question"], self.question)
        self.assertEqual(saved_answers[0]["evidence_snapshot"]["evidence"][0]["text"],
                         self.first.text)
        self.assertEqual(len(list_generation_attempts()), 1)
        self.assertIn(saved_answers[0]["id"], " ".join(item.value for item in app.success))
        app.run()
        self.assertEqual(len(list_answers()), 1)
        self.assertEqual(len(list_generation_attempts()), 1)
        self.post.assert_called_once()

    def test_citation_bracket_styles_are_equivalent_only_for_known_ids(self):
        sources = {"S1": self.first}
        self.assertEqual(validate_citations("Supported [S1].", sources), (("S1",), None))
        self.assertEqual(validate_citations("Supported 【S1】.", sources), (("S1",), None))
        self.assertEqual(validate_citations("Both [S1] and 【S1】.", sources), (("S1",), None))
        self.assertIsNotNone(validate_citations("Unknown 【S2】.", sources)[1])
        self.assertIsNotNone(validate_citations("Malformed 【S1].", sources)[1])
