"""Build overlapping word windows from a Stage 1 document."""

from dataclasses import dataclass, field
import re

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
    strategy: str = "word"
    start_char: int | None = None
    end_char: int | None = None
    _source_text: str | None = field(default=None, repr=False)

    @property
    def word_count(self) -> int:
        if self.strategy == "token":
            return len(self.text.split())
        return self.end_word - self.start_word + 1

    @property
    def text(self) -> str:
        if self.strategy == "token":
            return self._source_text[self.start_char:self.end_char]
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


def chunk_document_tokens(document: LoadedDocument, chunk_size: int, overlap: int, model) -> list[DocumentChunk]:
    """Use tokenizer offsets to retain verbatim page text and character positions."""
    limit = getattr(model, "max_seq_length", None)
    if type(limit) is not int or limit < 1:
        raise ValueError("The embedding model has no valid sequence limit.")
    tokenizer = model.tokenizer
    special = tokenizer.num_special_tokens_to_add(pair=False)
    if (type(chunk_size) is not int or not special < chunk_size <= limit
            or type(overlap) is not int or not 0 <= overlap < chunk_size - special):
        raise ValueError("Token chunk size must fit the model and exceed special tokens; overlap must be smaller than content size.")
    content_size = chunk_size - special
    sources = ([(page.number, page.text) for page in document.pages]
               if document.pages else [(None, document.text)])
    chunks = []
    for page_number, text in sources:
        if not text.strip():
            continue
        try:
            encoded = tokenizer(text, add_special_tokens=False, truncation=False,
                                return_offsets_mapping=True)
            offsets = encoded["offset_mapping"]
            ids = encoded["input_ids"]
        except Exception as error:
            raise ValueError("The embedding tokenizer must provide character offset mappings.") from error
        if len(offsets) != len(ids) or any(not isinstance(span, (tuple, list)) or len(span) != 2
                                           or not 0 <= span[0] < span[1] <= len(text) for span in offsets):
            raise ValueError("The embedding tokenizer returned invalid offsets.")
        words = list(re.finditer(r"\S+", text))
        start = 0
        while start < len(ids):
            stop = min(start + content_size, len(ids))
            char_start = offsets[start][0]
            while stop > start:
                char_end = offsets[stop - 1][1]
                source = text[char_start:char_end]
                if len(tokenizer(source, add_special_tokens=True, truncation=False)["input_ids"]) <= chunk_size:
                    break
                stop -= 1
            if stop == start:
                raise ValueError("A single source token exceeds the configured chunk size.")
            covered = [i for i, word in enumerate(words, 1)
                       if word.end() > char_start and word.start() < char_end]
            if not covered:
                raise ValueError("A token chunk did not overlap source words.")
            chunks.append(DocumentChunk(document.filename, page_number, len(chunks) + 1,
                                        covered[0], covered[-1], (), "token", char_start,
                                        char_end, text))
            if stop == len(ids):
                break
            start = max(start + 1, stop - overlap)
    return chunks
