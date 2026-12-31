"""Local Chroma storage for versioned AI Lab document chunks."""

from collections.abc import Sequence
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from chunking import DocumentChunk
from embeddings import EmbeddingResult


PREFIX = "ai-lab-v1-"
DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "chroma"


class VectorStoreError(Exception):
    """The local index could not be read or written."""


def database_path() -> Path:
    return Path(os.environ.get("AI_LAB_VECTOR_DB_PATH", DEFAULT_PATH)).expanduser().resolve()


@contextmanager
def open_store(path: Path):
    try:
        import chromadb
        from chromadb.config import Settings

        with chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False)) as client:
            yield client
    except Exception as error:
        raise VectorStoreError(f"Vector database at {path}: {error}") from error


def save_chunks(chunks: Sequence[DocumentChunk], result: EmbeddingResult, source_digest: str,
                chunk_size: int, overlap: int) -> bool:
    """Store one indexing version. Return False if it was already complete."""
    vectors = result.vectors
    if (not chunks or vectors.ndim != 2 or vectors.shape[0] != len(chunks)
            or not vectors.shape[1] or not np.isfinite(vectors).all()):
        raise VectorStoreError("Each chunk needs one finite embedding before saving.")
    filename = chunks[0].filename
    if any(c.filename != filename or c.chunk_id != i for i, c in enumerate(chunks, 1)):
        raise VectorStoreError("Expected a single document with chunks in their original order.")
    strategy = chunks[0].strategy
    if strategy not in ("word", "token") or any(c.strategy != strategy for c in chunks):
        raise VectorStoreError("All chunks must use one supported chunking strategy.")
    if not 0 <= overlap < chunk_size:
        raise VectorStoreError("Invalid chunk size or overlap.")
    metadata = dict(filename=filename, source_sha256=source_digest, chunk_size=chunk_size,
                    overlap=overlap, model=result.model_name, model_revision=result.model_revision,
                    dimensions=vectors.shape[1], expected_chunks=len(chunks))
    if strategy == "token":
        metadata.update(chunking_strategy="token", chunking_version=2)
    identity = json.dumps(metadata, sort_keys=True).encode("utf-8")
    version = sha256(identity).hexdigest()
    with open_store(database_path()) as client:
        collection = client.get_or_create_collection(
            name=PREFIX + version, embedding_function=None, metadata=metadata,
            configuration={"hnsw": {"space": "cosine"}},
        )
        if collection.count() == len(chunks):
            return False
        batch_size = min(256, client.get_max_batch_size())
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            records = []
            for chunk in batch:
                record = dict(metadata, index_version=version, chunk_id=chunk.chunk_id,
                              start_word=chunk.start_word, end_word=chunk.end_word)
                if chunk.start_char is not None:
                    record.update(start_char=chunk.start_char, end_char=chunk.end_char)
                if chunk.page_number is not None:
                    record["page_number"] = chunk.page_number
                records.append(record)
            collection.upsert(ids=[f"{version}-{c.chunk_id}" for c in batch],
                              embeddings=vectors[start:start + len(batch)],
                              documents=[c.text for c in batch], metadatas=records)
        return True


def list_indexes() -> list[dict]:
    """Read one summary per index version without loading stored text or vectors."""
    path = database_path()
    if not path.exists():
        return []
    with open_store(path) as client:
        rows = []
        for collection in client.list_collections():
            if collection.name.startswith(PREFIX):
                rows.append(dict(collection.metadata, version=collection.name[len(PREFIX):],
                                 stored_chunks=collection.count()))
        return sorted(rows, key=lambda row: (row["filename"], row["version"]))
