"""Offline contracts for optional Stage 12 context preparation."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from chunking import chunk_document, chunk_document_tokens
from context_optimization import (ContextOptions, compress_context, deduplicate_context,
                                  order_context, select_budgeted_context)
from document_loader import DocumentPage, LoadedDocument
from embeddings import EmbeddingResult
from model_config import DEFAULT_MODEL
from rag import prepare_answer
from retrieval import Hit, SearchResult
from vector_store import list_indexes, save_chunks
import test_vector_store


class Tokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, *, add_special_tokens=True, truncation=False,
                 return_offsets_mapping=False, **kwargs):
        import re
        def one(value):
            spans = [match.span() for match in re.finditer(r"\S+", value)]
            result = {"input_ids": list(range(len(spans) + (2 if add_special_tokens else 0)))}
            if return_offsets_mapping:
                result["offset_mapping"] = spans
            return result
        if isinstance(text, list):
            return {"input_ids": [one(value)["input_ids"] for value in text]}
        return one(text)


class Model:
    tokenizer = Tokenizer()
    max_seq_length = 6

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        return np.asarray([[1., 0.] if "river" in value.casefold() else [0., 1.]
                           for value in texts], dtype=np.float32)


def hit(key, text, **metadata):
    return Hit(key, 1, "source.txt", None, text, 0.9, metadata)


class ContextOptimisationTests(unittest.TestCase):
    def test_streamlit_context_controls_preview_without_generation(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma")))
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        indexed = [dict(version="v1", filename="source.txt", model="MiniLM",
                        model_revision="r", chunk_size=20, overlap=0, stored_chunks=2,
                        expected_chunks=2)]
        found = SearchResult([hit("a", "river evidence"), hit("b", "river evidence")],
                             0.01, 0, "dense")
        with patch("vector_store.list_indexes", return_value=indexed), \
             patch("retrieval.retrieve", return_value=found), \
             patch("rag.generate_response") as generate:
            app = AppTest.from_file(str(page)).run()
            app.text_input[0].set_value("Where is the river?")
            app.button[0].click().run()
            next(box for box in app.checkbox if box.label == "Enable context optimisation").set_value(True).run()
            next(box for box in app.checkbox if box.label == "Deduplicate exact text").set_value(True).run()
            self.assertFalse(app.exception)
            self.assertTrue(any("Tokens saved" in item.value for item in app.markdown))
            generate.assert_not_called()

    def test_streamlit_token_controls_and_context_diagnostics_without_api(self):
        self.addCleanup(st.cache_resource.clear)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma")))
        page = Path(__file__).parent / "lab_pages" / "document_intelligence.py"
        with patch("embeddings.load_embedding_model", return_value=Model()):
            app = AppTest.from_file(str(page)).run()
            app.file_uploader[0].set_value(("source.txt", b"alpha beta gamma delta", "text/plain")).run()
            next(box for box in app.selectbox if box.label == "Chunking strategy").set_value("token").run()
            self.assertFalse(app.exception)
            self.assertEqual(next(box for box in app.number_input
                                  if box.label == "Chunk size (tokens, including special tokens)").value, 6)
            self.assertEqual(app.code[-1].value, "alpha beta gamma delta")

    def test_token_windows_keep_verbatim_offsets_and_versioned_collections(self):
        document = LoadedDocument("source.pdf", 30, "alpha  beta gamma\ndelta", (
            DocumentPage(1, "alpha  beta gamma\ndelta"), DocumentPage(2, "")))
        chunks = chunk_document_tokens(document, 4, 1, Model())
        self.assertEqual([chunk.text for chunk in chunks], ["alpha  beta", "beta gamma", "gamma\ndelta"])
        self.assertEqual([(c.start_char, c.end_char, c.page_number) for c in chunks],
                         [(0, 11, 1), (7, 17, 1), (12, 23, 1)])
        self.assertTrue(all(c.strategy == "token" for c in chunks))
        self.assertRaises(ValueError, chunk_document_tokens, document, 7, 0, Model())
        self.assertRaises(ValueError, chunk_document_tokens, document, 4, 2, Model())
        self.assertEqual(chunk_document_tokens(LoadedDocument("blank.txt", 1, "  "), 4, 0, Model()), [])

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(test_vector_store.VectorStoreTests.remove_store, folder)
        self.enterContext(patch.dict("os.environ", AI_LAB_VECTOR_DB_PATH=str(Path(folder.name) / "chroma")))
        word = chunk_document(document, 2, 0)
        save_chunks(word, EmbeddingResult(np.ones((len(word), 2), dtype=np.float32), 6, 0),
                    "digest", 2, 0)
        save_chunks(chunks, EmbeddingResult(np.ones((len(chunks), 2), dtype=np.float32), 6, 0),
                    "digest", 4, 1)
        rows = list_indexes()
        self.assertEqual(len(rows), 2)
        self.assertEqual({row.get("chunking_strategy", "word") for row in rows}, {"word", "token"})

    def test_deduplication_provenance_and_conflict_guards(self):
        rows = [hit("a", "The river flows north."), hit("a", "The river flows north."),
                hit("b", "The river flows north.")]
        kept, report = deduplicate_context(rows, ids=True, exact=True)
        self.assertEqual([item.record_id for item in kept], ["a"])
        self.assertEqual(report["removed"], 2)
        self.assertEqual(report["provenance"]["a"], ["a", "a", "b"])
        vectors = {"a": np.array([1., 0.]), "b": np.array([1., 0.])}
        kept, _ = deduplicate_context([hit("a", "The gate opens at 9."),
                                       hit("b", "The gate opens at 10.")],
                                      semantic=True, vectors=vectors)
        self.assertEqual(len(kept), 2)
        kept, _ = deduplicate_context([hit("a", "The gate is open."),
                                       hit("b", "The gate is not open.")],
                                      semantic=True, vectors=vectors)
        self.assertEqual(len(kept), 2)

    def test_extract_compression_preserves_wording_offsets_and_qualifiers(self):
        original = hit("a", "The river is wide. The market sells bread.", start_char=100)
        compressed, report = compress_context([original], "river", Model(), threshold=0.5)
        self.assertEqual(compressed[0].text, "The river is wide.")
        self.assertEqual(compressed[0].metadata["context_spans"], [[100, 118]])
        self.assertGreater(report["tokens_saved"], 0)
        qualified = hit("b", "The gate is not open. Visitors wait outside.")
        self.assertEqual(compress_context([qualified], "gate", Model())[0][0].text, qualified.text)

    def test_budget_skips_oversized_chunk_then_orders_selected_evidence(self):
        rows = [hit("a", "x" * 300), hit("b", "short"), hit("c", "small")]
        selected, report = select_budgeted_context(
            rows, prefix='{"question":"Q","evidence":[', system_prompt="system",
            context_window=1000, max_input_tokens=1000, output_tokens=100,
            retrieval_budget=220, safety_margin=0, chat_overhead=0)
        self.assertEqual([item.record_id for item in selected], ["b", "c"])
        self.assertEqual(report["omitted"], 1)
        self.assertEqual(report["skipped_ids"], ["a"])
        self.assertEqual(report["selected_ids"], ["b", "c"])
        letters = [hit(key, key) for key in "ABCDEF"]
        self.assertEqual([item.record_id for item in order_context(letters, "boundary")],
                         list("ACEFDB"))
        self.assertEqual([item.record_id for item in order_context(letters, "ascending")],
                         list("FEDCBA"))
        self.assertEqual([item.record_id for item in order_context(letters, "relevance")],
                         list("ABCDEF"))
        self.assertEqual({item.record_id for item in order_context(letters, "boundary")},
                         {item.record_id for item in letters})

    def test_budget_exact_fit_and_zero_remainder(self):
        from context_optimization import estimated_tokens, evidence_entry
        item = hit("a", "short")
        cost = estimated_tokens(evidence_entry("S1", item))
        kwargs = dict(prefix='{"question":"Q","evidence":[', system_prompt="system",
                      context_window=1000, max_input_tokens=1000, output_tokens=100,
                      safety_margin=0, chat_overhead=0)
        selected, report = select_budgeted_context([item], retrieval_budget=cost, **kwargs)
        self.assertEqual([row.record_id for row in selected], ["a"])
        self.assertEqual(report["remaining_tokens"], 0)
        self.assertEqual(report["counting_method"],
                         "estimated UTF-8 bytes (1 byte = 1 estimated token)")
        selected, report = select_budgeted_context([item], retrieval_budget=0, **kwargs)
        self.assertEqual(selected, [])
        self.assertEqual(report["skipped_ids"], ["a"])

    def test_rag_prompt_uses_original_question_and_supplied_sources_only(self):
        result = SearchResult([hit("a", "river river"), hit("a", "river river"),
                               hit("b", "market")], 0, 0, "sparse")
        options = ContextOptions(deduplicate_ids=True, retrieval_token_budget=250,
                                 safety_margin=0, ordering="boundary")
        prepared = prepare_answer("Where is the river?", result, -1, DEFAULT_MODEL,
                                  context_options=options)
        self.assertIn("Where is the river?", prepared.prompt)
        self.assertEqual(len(prepared.sources), 2)
        self.assertEqual(prepared.diagnostics["deduplication"]["removed"], 1)
        self.assertNotIn("processed query", prepared.prompt)
        empty = prepare_answer("Where is the river?", result, -1, DEFAULT_MODEL,
                               context_options=replace(options, retrieval_token_budget=0))
        self.assertFalse(empty.sources)
        self.assertEqual(empty.diagnostics["budget"]["warning"],
                         "No safe retrieval context budget remains.")


if __name__ == "__main__":
    unittest.main()
