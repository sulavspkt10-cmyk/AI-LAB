"""Exercise Stage 3 offline without loading pretrained weights."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from streamlit.testing.v1 import AppTest

from chunking import chunk_document
from document_loader import load_document
from embeddings import EmbeddingError, MODEL_FILES, generate_embeddings, load_embedding_model


def example_chunks():
    return chunk_document(load_document("notes.txt", b"cat horse elephant"), 1, 0)


def fake_model():
    model = Mock(max_seq_length=10)
    model.get_sentence_embedding_dimension.return_value = 2
    # One token per character plus two special tokens.
    model.tokenizer.side_effect = lambda texts, **kwargs: {
        "input_ids": [list(range(len(text) + 2)) for text in texts]
    }
    model.encode.side_effect = lambda texts, **kwargs: np.array([[len(t), 1] for t in texts])
    return model


class EmbeddingTests(unittest.TestCase):
    def test_model_loader_repairs_incomplete_cache_then_uses_it_offline(self):
        hub, sentence_transformers = Mock(), Mock()
        modules = {"huggingface_hub": hub, "huggingface_hub.errors": Mock(LocalEntryNotFoundError=OSError),
                   "sentence_transformers": sentence_transformers}
        with tempfile.TemporaryDirectory() as folder, patch.dict("sys.modules", modules):
            hub.snapshot_download.return_value = folder
            load_embedding_model()
            calls = hub.snapshot_download.call_args_list
            self.assertTrue(calls[0].kwargs["local_files_only"])
            self.assertNotIn("local_files_only", calls[1].kwargs)
            for name in MODEL_FILES:
                path = Path(folder) / name
                path.parent.mkdir(exist_ok=True)
                path.touch()
            hub.snapshot_download.reset_mock()
            load_embedding_model()
            hub.snapshot_download.assert_called_once()
            self.assertTrue(hub.snapshot_download.call_args.kwargs["local_files_only"])
            sentence_transformers.SentenceTransformer.assert_called_with(
                folder, device="cpu", local_files_only=True)
            hub.snapshot_download.side_effect = PermissionError("access denied")
            with self.assertRaisesRegex(EmbeddingError, "access denied"):
                load_embedding_model()

    def test_batches_preserve_order_and_accept_exact_token_limit(self):
        model = fake_model()
        result = generate_embeddings(example_chunks(), model, 2)
        np.testing.assert_array_equal(result.vectors, [[3, 1], [5, 1], [8, 1]])
        self.assertEqual([call.args[0] for call in model.encode.call_args_list],
                         [["cat", "horse"], ["elephant"]])
        self.assertEqual(result.token_limit, 10)
        self.assertGreaterEqual(result.elapsed_seconds, 0)
        model.tokenizer.assert_called_with(["elephant"], truncation=False, padding=False,
                                           add_special_tokens=True)

    def test_oversize_in_later_batch(self):
        model = fake_model()
        model.max_seq_length = 9
        with self.assertRaisesRegex(EmbeddingError, r"Chunk 3 .*10 tokens.*limit is 9"):
            generate_embeddings(example_chunks(), model, 2)
        model.encode.assert_called_once()

    def test_empty_and_invalid_settings(self):
        model = fake_model()
        self.assertEqual(generate_embeddings([], model).vectors.shape, (0, 2))
        model.encode.assert_not_called()
        for size in [0, -1, 1.5, True]:
            with self.subTest(size=size), self.assertRaises(EmbeddingError):
                generate_embeddings(example_chunks(), model, size)
        model.max_seq_length = None
        with self.assertRaisesRegex(EmbeddingError, "valid token limit"):
            generate_embeddings(example_chunks(), model)

    def test_failed_inference_and_bad_outputs(self):
        model = fake_model()
        model.encode.side_effect = RuntimeError("out of memory")
        with self.assertRaisesRegex(EmbeddingError, "out of memory"):
            generate_embeddings(example_chunks(), model)
        model.encode.side_effect = None
        for output in [np.zeros((1, 2)), np.full((3, 2), np.nan)]:
            model.encode.return_value = output
            with self.assertRaisesRegex(EmbeddingError, "invalid embedding"):
                generate_embeddings(example_chunks(), model)

    def test_streamlit_generation_and_invalidation(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder) / "chroma")))
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        model = fake_model()
        with patch("embeddings.load_embedding_model", return_value=model) as load:
            app = AppTest.from_file(str(page)).run()
            app.file_uploader[0].set_value(("demo.txt", b"cat horse elephant", "text/plain")).run()
            app.number_input[0].set_value(1).run()
            load.assert_not_called()
            app.button[0].click().run()
            self.assertFalse(app.exception)
            metrics = {m.label: m.value for m in app.metric}
            self.assertEqual(metrics["Embeddings generated"], "3")
            self.assertEqual(metrics["Vector dimensions"], "2")
            app.number_input(key="document_chunk_id").set_value(2).run()
            self.assertIn("5.0", app.json[0].value)
            model.encode.assert_called_once()
            app.button[0].click().run()
            load.assert_called_once()
            app.number_input[0].set_value(2).run()
            self.assertFalse(app.json)
            app.button[0].click().run()
            self.assertIn("model limit", app.error[0].value)
            self.assertFalse(app.json)
            app.file_uploader[0].set_value(("demo.txt", b"bee", "text/plain")).run()
            app.button[0].click().run()
            self.assertTrue(app.json)
            app.file_uploader[0].set_value(("demo.txt", b"fly", "text/plain")).run()
            self.assertFalse(app.json)
            self.assertFalse(app.exception)
