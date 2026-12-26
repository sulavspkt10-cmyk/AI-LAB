"""Rank saved AI Lab chunks using a single local question embedding."""

from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter

from embeddings import MODEL_NAME, MODEL_REVISION, embed_question, load_embedding_model
from vector_store import PREFIX, VectorStoreError, database_path, open_store


@dataclass(frozen=True)
class Hit:
    record_id: str
    chunk_id: int
    filename: str
    page_number: int | None
    text: str
    similarity: float
    metadata: dict = field(default_factory=dict)
    bm25_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None
    rrf_score: float | None = None


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    elapsed_seconds: float
    skipped_versions: int
    mode: str = "dense"


def _metric(collection):
    configuration = collection.configuration or {}
    return (configuration.get("hnsw") or {}).get("space")


def _cosine_collection(client, source, count):
    metric = _metric(source)
    if metric == "cosine":
        return source
    if metric not in ("l2", "ip"):
        raise VectorStoreError(f"Cannot verify the distance metric for {source.name}.")

    # Stage 4 versions are immutable once complete. Use Chroma's source UUID
    # so a recreated collection cannot accidentally reuse a previous copy.
    origin = str(source.id)
    target = client.get_or_create_collection(
        name=f"ai-lab-cosine-{origin}", embedding_function=None,
        metadata={"source_id": origin}, configuration={"hnsw": {"space": "cosine"}},
    )
    if _metric(target) != "cosine" or (target.metadata or {}).get("source_id") != origin:
        raise VectorStoreError("The cosine copy has unexpected settings or source identity.")
    if target.count() != count:
        batch_size = min(256, client.get_max_batch_size())
        for offset in range(0, count, batch_size):
            batch = source.get(limit=batch_size, offset=offset,
                               include=["documents", "metadatas", "embeddings"])
            target.upsert(ids=batch["ids"], embeddings=batch["embeddings"],
                          documents=batch["documents"], metadatas=batch["metadatas"])
        if target.count() != count:
            raise VectorStoreError("The cosine copy is incomplete. Retry the search.")
    return target


def query_collection(collection, vector, limit: int) -> list[Hit]:
    """Rank up to limit chunks from one cosine collection with the pinned model."""
    hits = []
    matches = collection.query(
        query_embeddings=[vector], n_results=limit,
        where={"$and": [{"model": MODEL_NAME}, {"model_revision": MODEL_REVISION}]},
        include=["documents", "metadatas", "distances"],
    )
    for key, text, record, distance in zip(
        matches["ids"][0], matches["documents"][0], matches["metadatas"][0],
        matches["distances"][0], strict=True,
    ):
        if not isfinite(distance):
            raise VectorStoreError("Chroma returned a non-finite distance.")
        hits.append(Hit(key, record["chunk_id"], record["filename"], record.get("page_number"),
                        text, max(-1.0, min(1.0, 1.0 - distance)), dict(record)))
    return sorted(hits, key=lambda hit: (-hit.similarity, hit.record_id))


def retrieve(question: str, top_k: int, *, model_loader=load_embedding_model) -> SearchResult:
    """Search complete Stage 4 versions encoded with the pinned MiniLM revision."""
    started = perf_counter()
    question = question.strip()
    if not question:
        raise ValueError("Enter a question to search the saved documents.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Top-k must be a positive integer.")
    hits = []
    skipped = 0
    path = database_path()
    if path.exists():
        with open_store(path) as client:
            model = None
            vector = None
            for source in client.list_collections():
                if not source.name.startswith(PREFIX):
                    continue
                meta = source.metadata or {}
                count = source.count()
                if not count:
                    continue
                if (count != meta.get("expected_chunks") or meta.get("model") != MODEL_NAME
                        or meta.get("model_revision") != MODEL_REVISION):
                    skipped += 1
                    continue
                if model is None:
                    model = model_loader()
                if meta.get("dimensions") != model.get_sentence_embedding_dimension():
                    skipped += 1
                    continue
                if vector is None:
                    vector = embed_question(question, model)
                collection = _cosine_collection(client, source, count)
                hits.extend(query_collection(collection, vector, min(top_k, count)))
    hits.sort(key=lambda hit: (-hit.similarity, hit.record_id))
    return SearchResult(hits[:top_k], perf_counter() - started, skipped)
