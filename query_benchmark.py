"""Retrieval-only comparison of query processing on labelled benchmark corpora."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from time import perf_counter
from uuid import uuid4

from benchmark_datasets import DATASETS, load_dataset
from embeddings import MODEL_NAME, MODEL_REVISION, embed_question, load_embedding_model
from hybrid_retrieval import fuse_ranked_lists, reciprocal_rank_fusion
from query_processing import STRATEGIES, process_query
from rag_evaluation import CHUNK_WORDS, OVERLAP, _digest, _prepare_collection, score_ranking
from retrieval import SearchResult, query_collection
from sparse_retrieval import SparseIndex
from vector_store import database_path, open_store


def deduplicate_hits(hits):
    """Keep the first ranked occurrence of each stable chunk ID."""
    unique, seen = [], set()
    for hit in hits:
        if hit.record_id not in seen:
            unique.append(hit)
            seen.add(hit.record_id)
    return unique


def evaluate_rows(rows):
    answerable = [row for row in rows if row["recall"] is not None]
    unsupported = [row for row in rows if row["recall"] is None]
    def avg(values):
        values = list(values)
        return sum(values) / len(values) if values else None
    # Precision summaries cover answerable questions; unsupported retrieval is
    # measured separately on unanswerable questions. Empty final lists have no
    # returned-result precision and are excluded from this mean.
    returned = [row["returned_precision"] for row in answerable
                if row["returned_precision"] is not None]
    return dict(precision=avg(row["precision"] for row in answerable),
                returned_precision=avg(returned), returned_precision_denominator=len(returned),
                recall=avg(row["recall"] for row in answerable),
                mrr=avg(row["reciprocal_rank"] for row in answerable),
                candidate_recall=avg(row["candidate_recall"] for row in answerable),
                unsupported_rate=avg(row["unsupported_candidates"] > 0 for row in unsupported),
                mean_processing_ms=avg(row["processing_ms"] for row in rows),
                mean_retrieval_ms=avg(row["retrieval_ms"] for row in rows),
                mean_end_to_end_ms=avg(row["end_to_end_ms"] for row in rows),
                api_requests=sum(row["api_requests"] for row in rows),
                processing_tokens=(sum(row["processing_tokens"] or 0 for row in rows)
                                   if any(row["processing_tokens"] is not None for row in rows) else None))


def run_query_benchmark(strategies=("original",), *, dataset="aldermere", mode="hybrid",
                        method="rule", top_k=3, candidate_k=8, smoke=False,
                        max_queries=3, max_expansion_terms=2, cached=None,
                        processor=process_query, model_loader=load_embedding_model):
    selected = tuple(dict.fromkeys(strategies))
    if not selected or any(item not in STRATEGIES for item in selected) or mode not in ("dense", "sparse", "hybrid"):
        raise ValueError("Choose supported processing strategies and retrieval mode.")
    if type(top_k) is not int or top_k < 1 or type(candidate_k) is not int or candidate_k < 1:
        raise ValueError("Candidate and final limits must be positive.")
    passages, questions = load_dataset(dataset)
    questions = questions[:5] if smoke else questions
    model = model_loader() if mode != "sparse" else None
    config_base = dict(dataset=DATASETS[dataset][2], dataset_id=dataset, dataset_version=1,
                       corpus_hash=_digest(passages), questions_hash=_digest(questions),
                       chunk_words=CHUNK_WORDS, overlap=OVERLAP, model=MODEL_NAME,
                       revision=MODEL_REVISION)
    with open_store(database_path()) as client:
        collection = _prepare_collection(client, passages, config_base, model or model_loader())
        stored = collection.get(include=["documents", "metadatas"])
        records = tuple((key, text, json.dumps(meta, sort_keys=True)) for key, text, meta in
                        zip(stored["ids"], stored["documents"], stored["metadatas"], strict=True))
        sparse = SparseIndex(records) if mode != "dense" else None
        runs = []
        comparison_id = str(uuid4())
        transforms = {}
        for strategy in selected:
            rows = []
            for item in questions:
                total_started = perf_counter()
                question = item["question"]
                cache_key = (dataset, item["id"], strategy, method, max_queries, max_expansion_terms)
                cached_queries = cached.get(cache_key) if cached is not None else None
                if cached is not None and cached_queries is None:
                    raise ValueError("A selected transformation is missing from the cache. Run live processing first.")
                if cached_queries is not None:
                    # Cached transformations are validated by the same query and count bounds.
                    from query_processing import ProcessedQuery, _unique, _safe
                    queries = _unique(cached_queries, max_queries)
                    if not queries or any(not _safe(question, query) for query in queries):
                        raise ValueError("Cached transformation is empty or loses a query constraint.")
                    processed = ProcessedQuery(question, strategy, queries, "cached")
                else:
                    processed = processor(question, strategy, method, max_queries=max_queries,
                                          max_expansion_terms=max_expansion_terms)
                transforms[cache_key] = list(processed.generated_queries)
                started = perf_counter()
                lists = []
                for query in processed.generated_queries:
                    dense = query_collection(collection, embed_question(query, model), candidate_k) if mode != "sparse" else []
                    sparse_hits = sparse.search(query, candidate_k) if sparse else []
                    lists.append(reciprocal_rank_fusion(dense, sparse_hits, limit=candidate_k)
                                 if mode == "hybrid" else dense if mode == "dense" else sparse_hits)
                candidates = deduplicate_hits(fuse_ranked_lists(lists, limit=candidate_k)[0]
                                              if len(lists) > 1 else lists[0][:candidate_k])
                retrieval_ms = (perf_counter() - started) * 1000
                final = candidates[:top_k]
                end_to_end_ms = (perf_counter() - total_started) * 1000
                relevant = set(item["relevant_passages"])
                final_ids = [hit.record_id for hit in final]
                candidate_ids = [hit.record_id for hit in candidates]
                metrics = score_ranking(final_ids, relevant, top_k)
                rows.append(dict(**item, **metrics, hits=[asdict(hit) for hit in final],
                                 candidates=[asdict(hit) for hit in candidates],
                                 candidate_recall=len(set(candidate_ids) & relevant) / len(relevant) if relevant else None,
                                 returned_precision=len(set(final_ids) & relevant) / len(final_ids) if final_ids else None,
                                 returned_count=len(final_ids), candidate_count=len(candidate_ids),
                                 processing_ms=processed.latency_seconds * 1000,
                                 retrieval_ms=retrieval_ms,
                                 end_to_end_ms=end_to_end_ms,
                                 api_requests=processed.api_request_count,
                                 processing_tokens=processed.total_tokens,
                                 generated_queries=list(processed.generated_queries),
                                 processing_method=processed.method,
                                 warnings=list(processed.warnings),
                                 sources={key: passages[key] for key in sorted(relevant)}))
            config = dict(config_base, query_strategy=strategy, processing_method=method,
                          retrieval_mode=mode, top_k=top_k, candidate_k=candidate_k,
                          smoke=smoke, max_queries=max_queries,
                          max_expansion_terms=max_expansion_terms, comparison_id=comparison_id,
                          transformation_source="cached" if cached is not None else "live",
                          returned_precision_population="answerable_nonempty",
                          metric_version=6)
            runs.append(dict(id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                             config=config, summary=evaluate_rows(rows), results=rows))
    return runs, transforms
