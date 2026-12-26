"""Controlled local comparison of dense, BM25 and RRF retrieval."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from statistics import mean
from time import perf_counter
from uuid import uuid4

from benchmark_datasets import DATASETS, load_dataset
from embeddings import MODEL_NAME, MODEL_REVISION, embed_question, load_embedding_model
from hybrid_retrieval import reciprocal_rank_fusion
from rag_evaluation import CHUNK_WORDS, OVERLAP, _digest, _prepare_collection, _average, score_ranking
from reranker import MODEL_NAME as RERANKER_NAME, MODEL_REVISION as RERANKER_REVISION
from reranker import load_reranker, rank_candidates
from retrieval import query_collection
from sparse_retrieval import SparseIndex
from vector_store import database_path, open_store


CONFIGURATIONS = {
    "dense": ("Dense", "dense", False),
    "dense_reranked": ("Dense + reranking", "dense", True),
    "sparse": ("Sparse BM25", "sparse", False),
    "sparse_reranked": ("Sparse BM25 + reranking", "sparse", True),
    "hybrid": ("Hybrid RRF", "hybrid", False),
    "hybrid_reranked": ("Hybrid RRF + reranking", "hybrid", True),
}


def _pool(question, mode, collection, model, sparse_index, settings):
    started = perf_counter()
    dense_hits = []
    sparse_hits = []
    dense_ms = sparse_ms = fusion_ms = None
    if mode in ("dense", "hybrid"):
        branch_started = perf_counter()
        vector = embed_question(question, model)
        dense_hits = query_collection(collection, vector, settings["dense_k"])
        dense_hits = [replace(hit, dense_rank=rank) for rank, hit in enumerate(dense_hits, 1)]
        dense_ms = (perf_counter() - branch_started) * 1000
    eligible_dense = [hit for hit in dense_hits if hit.similarity >= settings["threshold"]]
    if mode in ("sparse", "hybrid"):
        branch_started = perf_counter()
        sparse_hits = sparse_index.search(question, settings["sparse_k"])
        sparse_ms = (perf_counter() - branch_started) * 1000
    if mode == "hybrid":
        branch_started = perf_counter()
        candidates = reciprocal_rank_fusion(
            eligible_dense, sparse_hits, k=settings["rrf_k"], limit=settings["fused_limit"])
        fusion_ms = (perf_counter() - branch_started) * 1000
    else:
        candidates = eligible_dense if mode == "dense" else sparse_hits
    unique_before_limit = len({hit.record_id for hit in eligible_dense + sparse_hits})
    return dict(dense_hits=dense_hits, sparse_hits=sparse_hits, candidates=candidates,
                dense_eligible_count=len(eligible_dense), unique_before_limit=unique_before_limit,
                retrieval_ms=(perf_counter() - started) * 1000, dense_ms=dense_ms,
                sparse_ms=sparse_ms, fusion_ms=fusion_ms)


def _execute(question, mode, reranking, collection, model, sparse_index, cross_model, settings):
    started = perf_counter()
    pool = _pool(question, mode, collection, model, sparse_index, settings)
    rerank_started = perf_counter()
    ranking = rank_candidates(question, pool["candidates"], settings["top_k"], reranking,
                              model_loader=lambda: cross_model)
    reranking_ms = (perf_counter() - rerank_started) * 1000 if reranking else 0.0
    return pool, ranking, dict(retrieval_ms=pool["retrieval_ms"], dense_ms=pool["dense_ms"],
                               sparse_ms=pool["sparse_ms"], fusion_ms=pool["fusion_ms"],
                               reranking_ms=reranking_ms,
                               end_to_end_ms=(perf_counter() - started) * 1000)


def _result(question, pool, ranking, samples, top_k, passages):
    relevant = set(question["relevant_passages"])
    final_ids = [hit.record_id for hit in ranking.hits]
    candidate_ids = [hit.record_id for hit in pool["candidates"]]
    dense_ids = [hit.record_id for hit in pool["dense_hits"]]
    sparse_ids = [hit.record_id for hit in pool["sparse_hits"]]
    reranked_ids = [entry.hit.record_id for entry in ranking.scores]

    def position(ids, key):
        return ids.index(key) + 1 if key in ids else None

    positions = {key: dict(original=position(candidate_ids, key),
                           dense=position(dense_ids, key), sparse=position(sparse_ids, key),
                           reranked=position(reranked_ids, key), final=position(final_ids, key))
                 for key in relevant}
    timing = {name + "_latency_samples_ms": [sample[name + "_ms"] for sample in samples
                                              if sample[name + "_ms"] is not None]
              for name in ("dense", "sparse", "fusion", "reranking", "end_to_end")}
    metrics = score_ranking(final_ids, relevant, top_k)
    returned_precision = (len(set(final_ids) & relevant) / len(final_ids)
                          if final_ids else None)
    return dict(**question, **metrics, returned_precision=returned_precision,
                returned_count=len(final_ids), candidate_count=len(candidate_ids),
                dense_candidate_count=len(dense_ids),
                dense_eligible_count=pool["dense_eligible_count"],
                sparse_candidate_count=len(sparse_ids),
                branch_candidate_total=len(dense_ids) + len(sparse_ids),
                unique_before_limit_count=pool["unique_before_limit"],
                candidate_recall=(len(set(candidate_ids) & relevant) / len(relevant)
                                  if relevant else None),
                hard_negative_hit=(bool(set(final_ids) & set(question["hard_negative_passages"]))
                                   if relevant else None),
                relevant_positions=positions,
                latency_ms=mean(sample["retrieval_ms"] for sample in samples),
                retrieval_latency_samples_ms=[sample["retrieval_ms"] for sample in samples],
                reranking_ms=mean(sample["reranking_ms"] for sample in samples),
                reranking_latency_samples_ms=timing["reranking_latency_samples_ms"],
                end_to_end_latency_ms=mean(timing["end_to_end_latency_samples_ms"]),
                end_to_end_latency_samples_ms=timing["end_to_end_latency_samples_ms"],
                dense_latency_samples_ms=timing["dense_latency_samples_ms"],
                sparse_latency_samples_ms=timing["sparse_latency_samples_ms"],
                fusion_latency_samples_ms=timing["fusion_latency_samples_ms"],
                hits=[asdict(hit) for hit in ranking.hits],
                candidates=[asdict(hit) for hit in pool["candidates"]],
                dense_candidates=[asdict(hit) for hit in pool["dense_hits"]],
                sparse_candidates=[asdict(hit) for hit in pool["sparse_hits"]],
                reranked=[asdict(entry) for entry in ranking.scores],
                sources={key: passages[key] for key in sorted(relevant)})


def summarize_comparison(rows):
    answerable = [row for row in rows if row["recall"] is not None]
    unanswerable = [row for row in rows if row["recall"] is None]
    returned_defined = [row["returned_precision"] for row in rows
                        if row["returned_precision"] is not None]
    return dict(precision=_average(row["precision"] for row in answerable),
                recall=_average(row["recall"] for row in answerable),
                mrr=_average(row["reciprocal_rank"] for row in answerable),
                candidate_recall=_average(row["candidate_recall"] for row in answerable),
                unsupported_rate=_average(row["unsupported_candidates"] > 0
                                          for row in unanswerable),
                hard_negative_rate=_average(row["hard_negative_hit"] for row in answerable),
                returned_precision=_average(returned_defined),
                returned_precision_denominator=len(returned_defined),
                mean_returned_count=_average(row["returned_count"] for row in rows),
                mean_candidate_count=_average(row["candidate_count"] for row in rows),
                mean_dense_candidate_count=_average(row["dense_candidate_count"] for row in rows),
                mean_sparse_candidate_count=_average(row["sparse_candidate_count"] for row in rows),
                mean_latency_ms=_average(row["latency_ms"] for row in rows),
                mean_end_to_end_latency_ms=_average(row["end_to_end_latency_ms"] for row in rows),
                mean_dense_ms=_average(value for row in rows for value in row["dense_latency_samples_ms"]),
                mean_sparse_ms=_average(value for row in rows for value in row["sparse_latency_samples_ms"]),
                mean_fusion_ms=_average(value for row in rows for value in row["fusion_latency_samples_ms"]),
                mean_reranking_ms=_average(value for row in rows for value in row["reranking_latency_samples_ms"]))


def run_configurations(configurations=None, *, dataset="aldermere", top_k=3,
                       dense_k=8, sparse_k=8, fused_limit=12, threshold=0.3,
                       k1=1.5, b=0.75, rrf_k=60, repetitions=3,
                       model_loader=load_embedding_model, reranker_loader=load_reranker):
    """Return one saved-run payload per selected configuration, without LLM calls."""
    selected = list(CONFIGURATIONS) if configurations is None else list(dict.fromkeys(configurations))
    if not selected or any(key not in CONFIGURATIONS for key in selected):
        raise ValueError("Select at least one supported retrieval configuration.")
    if (any(type(value) is not int or value < 1 for value in
            (top_k, dense_k, sparse_k, fused_limit, rrf_k))
            or type(repetitions) is not int or not 1 <= repetitions <= 10
            or not -1 <= threshold <= 1 or not 0 < k1 <= 10 or not 0 <= b <= 1):
        raise ValueError("Invalid candidate limits, threshold, BM25, RRF or timing settings.")
    passages, questions = load_dataset(dataset)
    settings = dict(top_k=top_k, dense_k=dense_k, sparse_k=sparse_k,
                    fused_limit=fused_limit, threshold=threshold, k1=k1, b=b,
                    rrf_k=rrf_k, repetitions=repetitions)
    corpus_hash = _digest(passages)
    questions_hash = _digest(questions)
    base_config = dict(dataset=DATASETS[dataset][2], dataset_id=dataset, dataset_version=1,
                       corpus_hash=corpus_hash, questions_hash=questions_hash,
                       chunk_words=CHUNK_WORDS, overlap=OVERLAP,
                       model=MODEL_NAME, revision=MODEL_REVISION,
                       reranker_model=RERANKER_NAME, reranker_revision=RERANKER_REVISION,
                       metric_version=4, timing_version=2,
                       timing_definition="warm direct end-to-end, including selection",
                       **settings)
    setup_started = perf_counter()
    model = model_loader()
    model_load_ms = (perf_counter() - setup_started) * 1000
    with open_store(database_path()) as client:
        stage_started = perf_counter()
        collection = _prepare_collection(client, passages, base_config, model)
        corpus_setup_ms = (perf_counter() - stage_started) * 1000
        sparse_index = None
        sparse_index_ms = None
        if any(CONFIGURATIONS[key][1] != "dense" for key in selected):
            stage_started = perf_counter()
            stored = collection.get(include=["documents", "metadatas"])
            records = tuple((key, text, json.dumps(metadata, sort_keys=True))
                            for key, text, metadata in zip(stored["ids"], stored["documents"],
                                                            stored["metadatas"], strict=True))
            sparse_index = SparseIndex(records, k1=k1, b=b)
            sparse_index_ms = (perf_counter() - stage_started) * 1000
        cross_model = None
        reranker_load_ms = None
        if any(CONFIGURATIONS[key][2] for key in selected):
            stage_started = perf_counter()
            cross_model = reranker_loader()
            reranker_load_ms = (perf_counter() - stage_started) * 1000

        for key in selected:
            _, mode, enabled = CONFIGURATIONS[key]
            _execute(questions[0]["question"], mode, enabled, collection, model,
                     sparse_index, cross_model, settings)

        records_by_config = {key: [] for key in selected}
        pool_ids = {mode: [] for mode in {CONFIGURATIONS[key][1] for key in selected}}
        for question in questions:
            canonical = {mode: _pool(question["question"], mode, collection, model,
                                     sparse_index, settings) for mode in pool_ids}
            for mode, pool in canonical.items():
                pool_ids[mode].append([hit.record_id for hit in pool["candidates"]])
            for key in selected:
                _, mode, enabled = CONFIGURATIONS[key]
                pool = canonical[mode]
                ranking = rank_candidates(question["question"], pool["candidates"], top_k,
                                          enabled, model_loader=lambda: cross_model)
                samples = []
                for _ in range(repetitions):
                    _, _, sample = _execute(question["question"], mode, enabled, collection,
                                            model, sparse_index, cross_model, settings)
                    samples.append(sample)
                records_by_config[key].append(_result(question, pool, ranking, samples,
                                                      top_k, passages))

    comparison_id = str(uuid4())
    setup = dict(model_load_ms=model_load_ms, corpus_setup_ms=corpus_setup_ms,
                 sparse_index_ms=sparse_index_ms, reranker_load_ms=reranker_load_ms)
    runs = []
    for key in selected:
        label, mode, enabled = CONFIGURATIONS[key]
        rows = records_by_config[key]
        config = dict(base_config, configuration=key, label=label, retrieval_mode=mode,
                      reranking=enabled, comparison_id=comparison_id,
                      reranker_model=RERANKER_NAME if enabled else None,
                      reranker_revision=RERANKER_REVISION if enabled else None,
                      candidate_pool_hash=_digest(pool_ids[mode]),
                      setup_shared_across_configurations=True, setup_ms=setup)
        categories = {category: summarize_comparison([row for row in rows
                                                       if row["category"] == category])
                      for category in sorted({row["category"] for row in rows})}
        runs.append(dict(id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                         config=config, summary=dict(summarize_comparison(rows),
                                                     by_category=categories), results=rows))
    return runs
