"""Controlled, versioned context comparisons on the existing labelled RAG fixtures."""

from datetime import datetime, timezone
from dataclasses import asdict
from statistics import mean
from time import perf_counter
from uuid import uuid4

from benchmark_datasets import DATASETS, load_dataset
from comparative_benchmark import _pool
from context_optimization import ContextOptions, estimated_tokens
from embeddings import MODEL_NAME, MODEL_REVISION, load_embedding_model
from rag import generate_answer, prepare_answer
from rag_evaluation import CHUNK_WORDS, OVERLAP, _digest, _prepare_collection, score_ranking
from retrieval import SearchResult
from reranker import rank_candidates
from sparse_retrieval import SparseIndex
from vector_store import database_path, open_store
from model_config import DEFAULT_MODEL, MODELS
from rag import OUTPUT_TOKENS
import json


CONFIGURATIONS = {
    "baseline": ("Baseline", None),
    "dedup": ("Deduplication only", ContextOptions(deduplicate_ids=True, deduplicate_text=True)),
    "compression": ("Compression only", ContextOptions(compression=True)),
    "budget": ("Token budgeting only", ContextOptions(retrieval_token_budget=1024)),
    "combined": ("Combined", ContextOptions(deduplicate_ids=True, deduplicate_text=True,
                                                compression=True, retrieval_token_budget=1024)),
    "descending": ("Descending relevance", ContextOptions(ordering="relevance", retrieval_token_budget=1024)),
    "ascending": ("Ascending relevance", ContextOptions(ordering="ascending", retrieval_token_budget=1024)),
    "boundary": ("Boundary prioritisation", ContextOptions(ordering="boundary", retrieval_token_budget=1024)),
}


def evidence_retention(item, hits):
    """Confirm labelled verbatim evidence survives in supplied text, even after compression."""
    supplied = [hit.text for hit in hits]
    found = {key for key, passage in item["evidence"].items()
             if passage and any(passage in text for text in supplied)}
    relevant = set(item["relevant_passages"])
    return dict(retained=sorted(found), lost=sorted(relevant-found),
                retention=(len(found)/len(relevant) if relevant else None))


def _avg(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def summarize(rows):
    answerable = [row for row in rows if row["retrieval_recall"] is not None]
    return dict(retrieval_precision=_avg(row["retrieval_precision"] for row in answerable),
                retrieval_recall=_avg(row["retrieval_recall"] for row in answerable),
                retrieval_mrr=_avg(row["retrieval_mrr"] for row in answerable),
                evidence_retention=_avg(row["evidence_retention"] for row in answerable),
                relevant_evidence_lost=sum(len(row["relevant_evidence_lost"]) for row in rows),
                original_context_tokens=_avg(row["original_context_tokens"] for row in rows),
                final_context_tokens=_avg(row["final_context_tokens"] for row in rows),
                percentage_token_reduction=_avg(row["percentage_token_reduction"] for row in rows),
                optimisation_ms=_avg(row["optimisation_ms"] for row in rows),
                end_to_end_ms=_avg(row["end_to_end_ms"] for row in rows),
                generation_accuracy=_avg(row["generation_accuracy"] for row in rows),
                citation_validity=_avg(row["citation_validity"] for row in rows),
                faithfulness=None,
                api_requests=sum(row["api_requests"] for row in rows),
                provider_input_tokens=sum(row["provider_input_tokens"] or 0 for row in rows)
                if any(row["provider_input_tokens"] is not None for row in rows) else None,
                provider_output_tokens=sum(row["provider_output_tokens"] or 0 for row in rows)
                if any(row["provider_output_tokens"] is not None for row in rows) else None)


def _row(item, hits, retrieval_ms, config_key, model_name, embedding_model, generate, generator,
         top_k):
    start = perf_counter()
    original = item["question"]
    metrics = score_ranking([hit.record_id for hit in hits], item["relevant_passages"], top_k)
    options = CONFIGURATIONS[config_key][1]
    prepared = prepare_answer(original, SearchResult(hits, retrieval_ms/1000, 0, "hybrid"),
                              -1, model_name, context_options=options,
                              embedding_model_loader=lambda: embedding_model)
    optimisation_ms = (perf_counter()-start)*1000
    supplied = list(prepared.sources.values())
    retained = evidence_retention(item, supplied)
    original_tokens = sum(estimated_tokens(hit.text) for hit in hits)
    final_tokens = sum(estimated_tokens(hit.text) for hit in supplied)
    answer = None
    if generate:
        answer = generator(prepared)
    response = answer.response if answer else None
    expected = item["expected_answer"]
    accuracy = (int(expected.casefold().strip() in answer.text.casefold())
                if answer and expected else None)
    return dict(question_id=item["id"], question=original,
                retrieval_precision=metrics["precision"], retrieval_recall=metrics["recall"],
                retrieval_mrr=metrics["reciprocal_rank"],
                retrieval_ids=[hit.record_id for hit in hits],
                final_ids=[hit.record_id for hit in supplied],
                relevant_evidence_retained=retained["retained"],
                relevant_evidence_lost=retained["lost"], evidence_retention=retained["retention"],
                original_context_tokens=original_tokens, final_context_tokens=final_tokens,
                percentage_token_reduction=(100*(original_tokens-final_tokens)/original_tokens
                                            if original_tokens else 0.0),
                optimisation_ms=optimisation_ms,
                end_to_end_ms=retrieval_ms+(perf_counter()-start)*1000,
                generation_accuracy=accuracy,
                citation_validity=(int(answer.citation_error is None) if answer else None),
                faithfulness=None, api_requests=int(response is not None),
                provider_input_tokens=(response.input_tokens if response else None),
                provider_output_tokens=(response.output_tokens if response else None),
                answer=(answer.text if answer else None),
                diagnostics=prepared.diagnostics)


def run_context_benchmark(configurations=("baseline",), *, dataset="aldermere", mode="hybrid",
                          top_k=3, candidate_k=8, smoke=False, generation=False,
                          explicit_generation=False, answer_model=DEFAULT_MODEL,
                          model_loader=load_embedding_model, generator=generate_answer):
    """Retrieve once per question and replay identical ranked hits for every configuration."""
    selected = tuple(dict.fromkeys(configurations))
    if (not selected or any(key not in CONFIGURATIONS for key in selected)
            or mode not in ("dense", "sparse", "hybrid") or top_k < 1 or candidate_k < top_k):
        raise ValueError("Invalid context benchmark configurations or retrieval limits.")
    if generation and not explicit_generation:
        raise ValueError("Live generation requires an explicit generation benchmark action.")
    if answer_model not in MODELS:
        raise ValueError("Choose a configured answer model.")
    passages, questions = load_dataset(dataset)
    questions = questions[:3] if smoke else questions
    model = model_loader()
    base = dict(corpus_hash=_digest(passages), chunk_words=CHUNK_WORDS, overlap=OVERLAP,
                model=MODEL_NAME, revision=MODEL_REVISION)
    comparison_id = str(uuid4())
    results = {key: [] for key in selected}
    with open_store(database_path()) as client:
        collection = _prepare_collection(client, passages, base, model)
        sparse = None
        if mode != "dense":
            stored = collection.get(include=["documents", "metadatas"])
            records = tuple((key, text, json.dumps(meta, sort_keys=True)) for key, text, meta in
                            zip(stored["ids"], stored["documents"], stored["metadatas"], strict=True))
            sparse = SparseIndex(records)
        settings = dict(dense_k=candidate_k, sparse_k=candidate_k, fused_limit=candidate_k,
                        threshold=-1, rrf_k=60, top_k=top_k)
        for item in questions:
            started = perf_counter()
            pool = _pool(item["question"], mode, collection, model, sparse, settings)
            ranking = rank_candidates(item["question"], pool["candidates"], top_k, False)
            retrieval_ms = (perf_counter()-started)*1000
            frozen = list(ranking.hits)
            for key in selected:
                results[key].append(_row(item, frozen, retrieval_ms, key, answer_model,
                                         model, generation, generator, top_k))
    runs = []
    for key in selected:
        config = dict(base, benchmark_family="context", metric_version=7,
                      dataset=DATASETS[dataset][2], dataset_id=dataset,
                      questions_hash=_digest(questions), configuration=key,
                      label=CONFIGURATIONS[key][0], comparison_id=comparison_id,
                      retrieval_mode=mode, top_k=top_k, candidate_k=candidate_k,
                      answer_model=answer_model, generation=generation, smoke=smoke,
                      generation_settings=dict(temperature=0, top_p=1,
                                               max_output_tokens=min(OUTPUT_TOKENS,
                                                   MODELS[answer_model]["max_completion_tokens"])),
                      context_options=(asdict(CONFIGURATIONS[key][1])
                                       if CONFIGURATIONS[key][1] is not None else None),
                      counting_method="estimated UTF-8 bytes (1 byte = 1 estimated token)",
                      evidence_method="labelled verbatim excerpt in supplied text")
        rows = results[key]
        runs.append(dict(id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(),
                         config=config, summary=summarize(rows), results=rows))
    return runs
