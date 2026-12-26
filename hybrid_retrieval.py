"""Combine dense and sparse candidate lists with reciprocal rank fusion."""

from dataclasses import replace
from time import perf_counter

import retrieval
from retrieval import SearchResult
from sparse_retrieval import retrieve_sparse


def reciprocal_rank_fusion(dense, sparse, *, k: int = 60, limit: int | None = None):
    """Merge by stable record ID using ranks, never incomparable raw scores."""
    if type(k) is not int or k < 1:
        raise ValueError("RRF k must be a positive integer.")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("Candidate limit must be a positive integer.")
    merged = {}
    for branch, candidates in (("dense", dense), ("sparse", sparse)):
        for rank, hit in enumerate(candidates, 1):
            branch_rank = getattr(hit, f"{branch}_rank") or rank
            existing = merged.get(hit.record_id)
            if existing is not None and getattr(existing, f"{branch}_rank") is not None:
                continue
            if existing is not None and (existing.text != hit.text or existing.metadata != hit.metadata):
                raise ValueError("Conflicting chunks share a retrieval ID.")
            if existing is None:
                existing = hit
            values = {f"{branch}_rank": branch_rank,
                      "rrf_score": (existing.rrf_score or 0.0) + 1.0 / (k + branch_rank)}
            if branch == "dense":
                values["similarity"] = hit.similarity
            else:
                values["bm25_score"] = hit.bm25_score
            merged[hit.record_id] = replace(existing, **values)
    ranked = sorted(merged.values(), key=lambda hit: (-hit.rrf_score, hit.record_id))
    return ranked if limit is None else ranked[:limit]


def fuse_ranked_lists(lists, *, k: int = 60, limit: int | None = None):
    """RRF for any number of query result lists, keyed by stable chunk ID."""
    if type(k) is not int or k < 1 or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("RRF k and candidate limit must be positive integers.")
    merged, scores, provenance = {}, {}, {}
    for query_index, hits in enumerate(lists):
        seen = set()
        for rank, hit in enumerate(hits, 1):
            key = hit.record_id
            if key in seen:
                continue
            seen.add(key)
            if key in merged and (merged[key].text != hit.text or merged[key].metadata != hit.metadata):
                raise ValueError("Conflicting chunks share a retrieval ID.")
            merged.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
            provenance.setdefault(key, []).append(query_index)
    ranked = sorted(merged, key=lambda key: (-scores[key], key))
    if limit is not None:
        ranked = ranked[:limit]
    return [replace(merged[key], rrf_score=scores[key]) for key in ranked], provenance


def retrieve_mode(question: str, mode: str = "dense", *, dense_k: int = 5,
                  sparse_k: int = 5, k1: float = 1.5, b: float = 0.75,
                  rrf_k: int = 60, candidate_limit: int | None = None,
                  model_loader=None) -> SearchResult:
    """Search saved chunks without regenerating their embeddings."""
    if mode not in ("dense", "sparse", "hybrid"):
        raise ValueError("Choose dense, sparse or hybrid retrieval.")
    if not question.strip():
        raise ValueError("Enter a question to search the saved documents.")
    started = perf_counter()
    if mode == "sparse":
        return retrieve_sparse(question, sparse_k, k1=k1, b=b)
    dense_options = {"model_loader": model_loader} if model_loader is not None else {}
    dense = retrieval.retrieve(question, dense_k, **dense_options)
    if mode == "dense":
        return dense
    sparse = retrieve_sparse(question, sparse_k, k1=k1, b=b)
    hits = reciprocal_rank_fusion(dense.hits, sparse.hits, k=rrf_k, limit=candidate_limit)
    return SearchResult(hits, perf_counter() - started,
                        dense.skipped_versions + sparse.skipped_versions, "hybrid")
