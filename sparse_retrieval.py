"""BM25 search over complete Chroma document versions."""

from functools import lru_cache
import json
import re
from time import perf_counter

from rank_bm25 import BM25Okapi

from retrieval import Hit, SearchResult
from vector_store import PREFIX, VectorStoreError, database_path, open_store


TOKEN_PATTERN = re.compile(r"[^\W_]+(?:_[^\W_]+)*", re.UNICODE)


def tokenize(value: str) -> list[str]:
    """Keep underscore-delimited identifiers intact while splitting punctuation."""
    return TOKEN_PATTERN.findall(value.casefold())


def _corpus():
    """Read a fresh snapshot, including text, to detect edits even at the same count."""
    path = database_path()
    if not path.exists():
        return (), 0
    records = []
    skipped = 0
    with open_store(path) as client:
        for collection in client.list_collections():
            if not collection.name.startswith(PREFIX):
                continue
            metadata = collection.metadata or {}
            count = collection.count()
            if count != metadata.get("expected_chunks") or not count:
                skipped += 1
                continue
            batch_size = min(256, client.get_max_batch_size())
            rows = []
            for offset in range(0, count, batch_size):
                batch = collection.get(limit=batch_size, offset=offset,
                                       include=["documents", "metadatas"])
                rows.extend(zip(batch["ids"], batch["documents"], batch["metadatas"], strict=True))
            if (len(rows) != count or collection.count() != count
                    or len({key for key, _, _ in rows}) != count
                    or any(text is None or meta is None for _, text, meta in rows)):
                skipped += 1
                continue
            records.extend((key, text, json.dumps(meta, sort_keys=True)) for key, text, meta in rows)
    if len({key for key, _, _ in records}) != len(records):
        raise VectorStoreError("Saved chunks contain duplicate retrieval IDs across versions.")
    return tuple(sorted(records)), skipped


@lru_cache(maxsize=4)
def _index(records, k1, b):
    tokens = [tokenize(text) for _, text, _ in records]
    return BM25Okapi(tokens, k1=k1, b=b), tuple(frozenset(row) for row in tokens)


class SparseIndex:
    """Reusable BM25 index for one immutable snapshot of saved chunks."""

    def __init__(self, records, *, k1: float = 1.5, b: float = 0.75):
        if not 0 < k1 <= 10 or not 0 <= b <= 1:
            raise ValueError("BM25 k1 must be above zero and b must be between zero and one.")
        self.records = tuple(sorted(records))
        self.model, self.document_terms = _index(self.records, float(k1), float(b))

    def search(self, question: str, top_k: int) -> list[Hit]:
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Top-k must be a positive integer.")
        query_terms = tokenize(question)
        if not query_terms:
            return []
        term_set = set(query_terms)
        matching = [i for i, terms in enumerate(self.document_terms)
                    if terms & term_set]
        if not matching:
            return []
        scores = self.model.get_scores(query_terms)
        ranked = sorted((-float(scores[i]), self.records[i][0], i) for i in matching)[:top_k]
        hits = []
        for rank, (_, key, index_position) in enumerate(ranked, 1):
            _, text, raw_metadata = self.records[index_position]
            metadata = json.loads(raw_metadata)
            hits.append(Hit(key, metadata["chunk_id"], metadata["filename"],
                            metadata.get("page_number"), text, 0.0, metadata,
                            float(scores[index_position]), sparse_rank=rank))
        return hits


def retrieve_sparse(question: str, top_k: int, *, k1: float = 1.5,
                    b: float = 0.75) -> SearchResult:
    """Return matching saved chunks in global BM25 order."""
    if type(top_k) is not int or top_k < 1:
        raise ValueError("Top-k must be a positive integer.")
    if not 0 < k1 <= 10 or not 0 <= b <= 1:
        raise ValueError("BM25 k1 must be above zero and b must be between zero and one.")
    started = perf_counter()
    terms = tokenize(question)
    if not terms:
        return SearchResult([], perf_counter() - started, 0, "sparse")
    records, skipped = _corpus()
    if not records:
        return SearchResult([], perf_counter() - started, skipped, "sparse")
    hits = SparseIndex(records, k1=k1, b=b).search(question, top_k)
    return SearchResult(hits, perf_counter() - started, skipped, "sparse")
