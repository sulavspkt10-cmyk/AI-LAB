"""Extract text and source metadata from in-memory document uploads."""

import codecs
from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf


SUPPORTED_TYPES = ("pdf", "txt")


class DocumentLoadError(Exception):
    """An upload could not be read as a supported document."""


@dataclass(frozen=True)
class DocumentPage:
    number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    filename: str
    size_bytes: int
    text: str
    pages: tuple[DocumentPage, ...] = ()

    @property
    def page_count(self) -> int | None:
        return len(self.pages) if self.pages else None

    @property
    def word_count(self) -> int:
        return sum(1 for _ in re.finditer(r"\S+", self.text))

    @property
    def character_count(self) -> int:
        return len(self.text)


def _decode_text(data: bytes) -> str:
    encoding = "utf-8-sig"
    for markers, candidate in (
        ((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE), "utf-32"),
        ((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE), "utf-16"),
    ):
        if data.startswith(markers):
            encoding = candidate
            break
    try:
        text = data.decode(encoding)
    except UnicodeDecodeError as error:
        raise DocumentLoadError("Could not decode this TXT file. Try saving it as UTF-8.") from error
    if re.search(r"[\x00-\x08\x0e-\x1f\x7f]", text):
        raise DocumentLoadError("This file contains binary data. Please upload a plain text file.")
    return text


def _read_pdf_pages(data: bytes) -> tuple[DocumentPage, ...]:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as pdf:
            if not pdf.is_pdf:
                raise DocumentLoadError("This file is not a PDF.")
            if pdf.needs_pass:
                raise DocumentLoadError("This PDF requires a password. Upload an unlocked copy.")
            if not pdf.page_count:
                raise DocumentLoadError("This PDF has no pages.")
            return tuple(DocumentPage(number, page.get_text("text"))
                         for number, page in enumerate(pdf, start=1))
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase) as error:
        raise DocumentLoadError("Could not read this PDF. It may be damaged or incomplete.") from error


def load_document(filename: str, data: bytes) -> LoadedDocument:
    """Read upload bytes, retaining original 1-based page numbers for PDFs."""
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_TYPES:
        raise DocumentLoadError("Unsupported file type. Please upload a PDF or TXT file.")
    if not data:
        raise DocumentLoadError("This file is empty. Please choose a file with content.")
    if extension == "txt":
        return LoadedDocument(filename, len(data), _decode_text(data))
    pages = _read_pdf_pages(data)
    text = "\n".join(page.text for page in pages if page.text)
    return LoadedDocument(filename, len(data), text, pages)
