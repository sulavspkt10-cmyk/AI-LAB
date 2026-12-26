"""Generate local CPU embeddings in the order of the Stage 2 chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from chunking import DocumentChunk


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
# Only the text tokenizer, Sentence Transformers configuration and CPU weights.
MODEL_FILES = (
    "config.json", "config_sentence_transformers.json", "modules.json",
    "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt",
)


class EmbeddingError(Exception):
    """A model or chunk could not be processed."""


def model_cache_dir() -> Path:
    override = os.environ.get("AI_LAB_MODEL_CACHE")
    if override:
        return Path(override).expanduser()
    if os.name == "nt" and Path("D:/").is_dir():
        return Path("D:/AI-Lab/model-cache")
    return Path.home() / ".cache" / "ai-lab" / "models"


def load_embedding_model():
    """Use a complete local snapshot, downloading missing files on first use."""
    cache = model_cache_dir()
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from sentence_transformers import SentenceTransformer

        options = dict(repo_id=MODEL_NAME, revision=MODEL_REVISION, cache_dir=str(cache),
                       allow_patterns=list(MODEL_FILES))
        try:
            snapshot = Path(snapshot_download(**options, local_files_only=True))
        except LocalEntryNotFoundError:
            snapshot = None
        if snapshot is None or not all((snapshot / name).is_file() for name in MODEL_FILES):
            snapshot = Path(snapshot_download(**options))
        return SentenceTransformer(str(snapshot), device="cpu", local_files_only=True)
    except Exception as error:
        raise EmbeddingError(
            f"Could not load {MODEL_NAME}. Check the installed requirements, network access "
            f"for the first download, and write access to {cache}. Details: {error}"
        ) from error


@dataclass(frozen=True)
class EmbeddingResult:
    """Row i of vectors belongs to chunk i of the supplied sequence."""

    vectors: np.ndarray
    token_limit: int
    elapsed_seconds: float
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION


def _encode_batch(texts, model, batch_size, limit, dimensions, labels, advice):
    tokens = model.tokenizer(texts, truncation=False, padding=False, add_special_tokens=True)
    for label, ids in zip(labels, tokens["input_ids"], strict=True):
        if len(ids) > limit:
            raise EmbeddingError(f"{label} has {len(ids)} tokens. The model limit is {limit}, "
                                 f"including special tokens. {advice}")
    values = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                          show_progress_bar=False, device="cpu")
    if values.shape != (len(texts), dimensions) or not np.isfinite(values).all():
        raise EmbeddingError("The model returned invalid embedding vectors.")
    return values


def embed_question(question: str, model) -> np.ndarray:
    """Encode one question with the same tokenizer, token limit and CPU encoder as chunks."""
    try:
        return _encode_batch([question], model, 1, model.max_seq_length,
                             model.get_sentence_embedding_dimension(), ["The question"],
                             "Shorten the question and search again.")[0]
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError(f"Could not embed the question: {error}") from error


def generate_embeddings(chunks: Sequence[DocumentChunk], model, batch_size: int = 16) -> EmbeddingResult:
    if type(batch_size) is not int or batch_size < 1:
        raise EmbeddingError("Batch size must be a positive integer.")
    started = perf_counter()
    try:
        limit = model.max_seq_length
        if type(limit) is not int or limit < 1:
            raise EmbeddingError("The model did not provide a valid token limit.")
        dimensions = model.get_sentence_embedding_dimension()
        vectors = np.empty((len(chunks), dimensions), dtype=np.float32)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            texts = [chunk.text for chunk in batch]
            labels = []
            for chunk in batch:
                page = f", page {chunk.page_number}" if chunk.page_number is not None else ""
                labels.append(f"Chunk {chunk.chunk_id} ({chunk.filename}{page})")
            values = _encode_batch(texts, model, batch_size, limit, dimensions, labels,
                                   "Reduce the chunk size and generate again.")
            vectors[start:start + len(batch)] = values
        return EmbeddingResult(vectors, limit, perf_counter() - started)
    except EmbeddingError:
        raise
    except Exception as error:
        raise EmbeddingError(f"Embedding generation failed. Details: {error}") from error
