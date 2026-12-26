"""Build overlapping word windows from a Stage 1 document."""

from dataclasses import dataclass, field

from document_loader import LoadedDocument


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """One window, with inclusive, 1-based positions within its source page or TXT."""

    filename: str
    page_number: int | None
    chunk_id: int
    start_word: int
    end_word: int
    # Windows share the same words so high overlap does not duplicate page text in memory.
    _source_words: tuple[str, ...] = field(repr=False)

    @property
    def word_count(self) -> int:
        return self.end_word - self.start_word + 1

    @property
    def text(self) -> str:
        return " ".join(self._source_words[self.start_word - 1:self.end_word])


def chunk_document(document: LoadedDocument, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    """Return chunks in reading order. Blank pages contribute no chunks."""
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Chunk size must be a positive integer.")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("Overlap must be an integer from zero to one less than chunk size.")

    sources = ([(page.number, page.text) for page in document.pages]
               if document.pages else [(None, document.text)])
    chunks = []
    for page_number, text in sources:
        words = tuple(text.split())
        for start in range(0, len(words), chunk_size - overlap):
            end = min(start + chunk_size, len(words))
            chunks.append(DocumentChunk(document.filename, page_number, len(chunks) + 1,
                                        start + 1, end, words))
            if end == len(words):
                break
    return chunks
