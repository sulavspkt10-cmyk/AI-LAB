"""Offline extraction tests using documents generated in memory."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf
from streamlit.testing.v1 import AppTest

from document_loader import DocumentLoadError, load_document


def make_pdf(*texts, **save_options):
    with pymupdf.open() as pdf:
        for text in texts:
            page = pdf.new_page()
            if text:
                page.insert_text((72, 72), text)
        return pdf.tobytes(**save_options)


class DocumentLoaderTests(unittest.TestCase):
    def test_unicode_text_and_counts(self):
        text = "café\tworld\r\nhello  🌱"
        for encoding in ("utf-8", "utf-8-sig", "utf-16", "utf-32"):
            with self.subTest(encoding=encoding):
                data = text.encode(encoding)
                document = load_document("Notes.TXT", data)
                self.assertEqual(document.filename, "Notes.TXT")
                self.assertEqual(document.size_bytes, len(data))
                self.assertIsNone(document.page_count)
                self.assertEqual(document.text, text)
                self.assertEqual(document.word_count, 4)
                self.assertEqual(document.character_count, len(text))

    def test_pdf_preserves_text_order_and_blank_pages(self):
        data = make_pdf("First page", "", "Last page")
        document = load_document("Report.PDF", data)
        self.assertEqual(document.size_bytes, len(data))
        self.assertEqual(document.page_count, 3)
        self.assertEqual([(page.number, page.text.strip()) for page in document.pages],
                         [(1, "First page"), (2, ""), (3, "Last page")])
        self.assertEqual(document.text.split(), ["First", "page", "Last", "page"])
        self.assertEqual(document.word_count, 4)
        self.assertEqual(document.character_count, len(document.text))

    def test_blank_pdf(self):
        document = load_document("blank.pdf", make_pdf("", ""))
        self.assertEqual(document.page_count, 2)
        self.assertEqual((document.text, document.word_count, document.character_count), ("", 0, 0))

    def test_whitespace_text(self):
        document = load_document("blank.txt", b" \t\n")
        self.assertEqual((document.word_count, document.character_count), (0, 3))

    def test_invalid_uploads(self):
        for name, data, message in (
            ("empty.pdf", b"", "empty"),
            ("empty.txt", b"", "empty"),
            ("report.docx", b"data", "Unsupported"),
            ("no_extension", b"text", "Unsupported"),
            ("broken.pdf", b"%PDF-1.7\ntruncated", "Could not read"),
            ("fake.pdf", b"ordinary text", "Could not read"),
            ("broken.txt", b"invalid \xff", "decode"),
            ("binary.txt", b"PK\x03\x04", "binary"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(DocumentLoadError, message):
                load_document(name, data)

    def test_password_protected_pdf(self):
        data = make_pdf("Locked", encryption=pymupdf.PDF_ENCRYPT_AES_256,
                        owner_pw="owner", user_pw="reader")
        with self.assertRaisesRegex(DocumentLoadError, "password"):
            load_document("locked.pdf", data)

    def test_upload_page_through_app_navigation(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {
            "AI_LAB_DB_PATH": str(Path(temp) / "ai_lab.db"),
            "AI_LAB_VECTOR_DB_PATH": str(Path(temp) / "chroma")
        }):
            app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=15)
            app.run().switch_page("lab_pages/document_intelligence.py").run()
            self.assertEqual(app.title[0].value, "Document Intelligence")
            data = make_pdf("Hello from", "page two")
            app.file_uploader[0].set_value(("hello.pdf", data, "application/pdf")).run()
            self.assertFalse(app.exception)
            self.assertIn("hello.pdf", app.text[0].value)
            metrics = {item.label: item.value for item in app.metric}
            self.assertEqual(metrics, {"File size": f"{len(data):,} bytes", "Pages": "2",
                                       "Words": "4", "Characters": str(len("Hello from\n\npage two\n")),
                                       "Total chunks": "2", "Step size (words)": "160"})
            self.assertEqual(app.code[0].value.split(), ["Hello", "from", "page", "two"])
            app.file_uploader[0].set_value(("long.txt", b"x" * 2500, "text/plain")).run()
            self.assertEqual(app.code[0].value, "x" * 2000)
            self.assertNotIn("Pages", [item.label for item in app.metric])
            self.assertIn("2,500", app.caption[0].value)
            app.file_uploader[0].set_value(("bad.pdf", b"broken", "application/pdf")).run()
            self.assertIn("Could not read", app.error[0].value)
            self.assertFalse(app.code)
            app.file_uploader[0].clear().run()
            self.assertFalse(app.error)
            self.assertFalse(app.metric)
            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
