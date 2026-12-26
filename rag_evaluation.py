"""Local retrieval evaluation on the fixed Aldermere observatory fixture."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

from benchmark_datasets import DATASETS, load_dataset
from chunking import chunk_document
from document_loader import load_document
from embeddings import MODEL_NAME, MODEL_REVISION, embed_question, generate_embeddings, load_embedding_model
from retrieval import query_collection
import reranker
from vector_store import VectorStoreError, database_path, open_store


FIXTURE = Path(__file__).resolve().parent / "datasets" / "rag_v1"
CHUNK_WORDS = 64
OVERLAP = 0


def load_fixture():
    passages = json.loads((FIXTURE / "passages.json").read_text(encoding="utf8"))
    questions = json.loads((FIXTURE / "questions.json").read_text(encoding="utf8"))
    return passages, questions


def score_ranking(ranked_ids, relevant_ids, k):
    """Score the retained ranking. Unfilled ranks receive zero credit."""
    if type(k) is not int or k < 1:
        raise ValueError("K must be a positive integer.")
    relevant = set(relevant_ids)
    ranked = ranked_ids[:k]
    ranks = [rank for rank, key in enumerate(ranked, 1) if key in relevant]
    return {
        "precision": len(ranks) / k,
        "recall": len(ranks) / len(relevant) if relevant else None,
        "reciprocal_rank": 1 / ranks[0] if ranks else 0.0,
        "unsupported_candidates": None if relevant else len(ranked),
    }


def summarize(rows):
    answerable = [r for r in rows if r["recall"] is not None]
    unanswerable = [r for r in rows if r["recall"] is None]
    return {
        "precision": (_average(r["precision"] for r in answerable)),
        "recall": (_average(r["recall"] for r in answerable)),
        "mrr": (_average(r["reciprocal_rank"] for r in answerable)),
        "unsupported_rate": (_average(r["unsupported_candidates"] > 0 for r in unanswerable)),
        "mean_latency_ms": (_average(r["latency_ms"] for r in rows)),
    }


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _prepare_collection(client, passages, config, model):
    identity = {key: config[key] for key in ("corpus_hash", "chunk_words", "overlap", "model", "revision")}
    collection = client.get_or_create_collection(
        name="ai-lab-benchmark-" + _digest(identity), metadata=identity,
        configuration={"hnsw": {"space": "cosine"}}, embedding_function=None,
    )
    stored_ids = set(collection.get(include=[])["ids"])
    if (collection.metadata != identity or collection.configuration["hnsw"]["space"] != "cosine"
            or stored_ids.difference(passages)):
        raise VectorStoreError("Unexpected benchmark collection contents or configuration.")
    if stored_ids == passages.keys():
        return collection
    chunks = []
    for key, text in passages.items():
        document = load_document(key + ".txt", text.encode())
        chunk, = chunk_document(document, CHUNK_WORDS, OVERLAP)
        chunks.append(chunk)
    vectors = generate_embeddings(chunks, model).vectors
    collection.upsert(ids=list(passages), documents=[c.text for c in chunks], embeddings=vectors,
                      metadatas=[dict(filename=c.filename, chunk_id=c.chunk_id, model=MODEL_NAME,
                                      model_revision=MODEL_REVISION) for c in chunks])
    return collection


def _average(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def extended_summary(rows):
    """Macro averages use only questions for which each metric is defined."""
    embedding_search_ms = _average(r["latency_ms"] for r in rows)
    reranking_ms = _average(r["reranking_ms"] for r in rows)
    return dict(summarize(rows),
                candidate_recall=_average(r["candidate_recall"] for r in rows),
                hard_negative_rate=_average(r["hard_negative_hit"] for r in rows),
                 mean_reranking_ms=reranking_ms,
                 estimated_combined_latency_ms=(embedding_search_ms + reranking_ms
                                                if embedding_search_ms is not None else None),
                 mean_end_to_end_latency_ms=_average(r["end_to_end_latency_ms"] for r in rows))


def evaluate_hits(question, candidates, ranking, top_k, latency_samples, reranking_samples,
                  end_to_end_samples):
    relevant = question["relevant_passages"]
    final_ids = [h.record_id for h in ranking.hits]
    original_ids = [h.record_id for h in candidates]
    reranked_ids = [r.hit.record_id for r in ranking.scores]
    negatives = question["hard_negative_passages"]
    positions = {key: dict(original=original_ids.index(key) + 1 if key in original_ids else None,
                           reranked=reranked_ids.index(key) + 1 if key in reranked_ids else None,
                           final=final_ids.index(key) + 1 if key in final_ids else None)
                 for key in relevant}
    return dict(**question, **score_ranking(final_ids, relevant, top_k),
                candidate_recall=len(set(original_ids) & set(relevant)) / len(relevant) if relevant else None,
                hard_negative_hit=bool(set(final_ids) & set(negatives)) if relevant else None,
                relevant_positions=positions, latency_ms=mean(latency_samples),
                retrieval_latency_samples_ms=latency_samples, reranking_latency_samples_ms=reranking_samples,
                 reranking_ms=mean(reranking_samples),
                 end_to_end_latency_ms=mean(end_to_end_samples),
                 end_to_end_latency_samples_ms=end_to_end_samples,
                 hits=[asdict(h) for h in ranking.hits],
                candidates=[asdict(h) for h in candidates], reranked=[asdict(r) for r in ranking.scores])


def _run(top_k, threshold, *, model_loader, candidate_k, modes, reranker_loader, dataset, repetitions):
    if type(top_k) is not int or top_k < 1 or not -1 <= threshold <= 1:
        raise ValueError("Choose a positive top-k and a cosine threshold from -1 to 1.")
    candidate_k = top_k if candidate_k is None else candidate_k
    if type(candidate_k) is not int or candidate_k < top_k:
        raise ValueError("Candidate K must be at least final K.")
    if type(repetitions) is not int or not 1 <= repetitions <= 10:
        raise ValueError("Latency repetitions must be between 1 and 10.")
    passages, questions = load_dataset(dataset)
    config = dict(dataset=DATASETS[dataset][2], dataset_id=dataset, dataset_version=1,
                  corpus_hash=_digest(passages), questions_hash=_digest(questions),
                  chunk_words=CHUNK_WORDS, overlap=OVERLAP, model=MODEL_NAME, revision=MODEL_REVISION,
                  top_k=top_k, threshold=threshold, candidate_k=candidate_k, repetitions=repetitions,
                  warmup=True, candidate_filter="none; cosine threshold after ordering",
                   metric_version=3)
    model = model_loader()
    cross_model = reranker_loader() if True in modes else None
    records = {mode: [] for mode in modes}
    comparison_id = str(uuid4()) if len(modes) > 1 else None
    with open_store(database_path()) as client:
        collection = _prepare_collection(client, passages, config, model)
        warm_question = questions[0]["question"]
        warm_vector = embed_question(warm_question, model)
        warm_hits = query_collection(collection, warm_vector, min(candidate_k, len(passages)))
        reranker.rank_candidates(warm_question, warm_hits, top_k, True in modes, threshold,
                                 model_loader=lambda: cross_model)
        for question in questions:
            samples = []
            # Repeated queries measure warm latency. The first pool is frozen for both modes.
            for repeat in range(repetitions):
                started = perf_counter()
                vector = embed_question(question["question"], model)
                queried = query_collection(collection, vector, min(candidate_k, len(passages)))
                samples.append((perf_counter() - started) * 1000)
                if repeat == 0:
                    hits = queried
            for mode in modes:
                reranking_samples = []
                for repeat in range(repetitions):
                    ranking = reranker.rank_candidates(question["question"], hits, top_k, mode, threshold,
                                                       model_loader=lambda: cross_model)
                    reranking_samples.append(ranking.elapsed_seconds * 1000)
                end_to_end_samples = []
                for repeat in range(repetitions):
                    started = perf_counter()
                    vector = embed_question(question["question"], model)
                    complete_hits = query_collection(collection, vector, min(candidate_k, len(passages)))
                    reranker.rank_candidates(question["question"], complete_hits, top_k, mode, threshold,
                                             model_loader=lambda: cross_model)
                    end_to_end_samples.append((perf_counter() - started) * 1000)
                row = evaluate_hits(question, hits, ranking, top_k, samples, reranking_samples,
                                    end_to_end_samples)
                row["sources"] = {key: passages[key] for key in question["relevant_passages"]}
                records[mode].append(row)
    pool_hash = _digest([[r["candidates"] for r in records[mode]] for mode in modes[:1]])
    runs = []
    for mode, rows in records.items():
        settings = dict(config, reranking=mode, comparison_id=comparison_id, candidate_pool_hash=pool_hash,
                        reranker_model=reranker.MODEL_NAME if mode else None,
                        reranker_revision=reranker.MODEL_REVISION if mode else None)
        categories = {cat: extended_summary([r for r in rows if r["category"] == cat])
                      for cat in sorted({r["category"] for r in rows})}
        runs.append(dict(id=str(uuid4()), timestamp=datetime.now(timezone.utc).isoformat(), config=settings,
                         summary=dict(extended_summary(rows), by_category=categories), results=rows))
    return runs


def run_benchmark(top_k, threshold, *, model_loader=load_embedding_model, candidate_k=None, reranking=False,
                  reranker_loader=reranker.load_reranker, dataset="aldermere", repetitions=1):
    """Run one mode with warm models on a selected immutable fixture."""
    return _run(top_k, threshold, model_loader=model_loader, candidate_k=candidate_k, modes=[reranking],
                reranker_loader=reranker_loader, dataset=dataset, repetitions=repetitions)[0]


def run_comparison(top_k, threshold, *, model_loader=load_embedding_model, candidate_k=None,
                   reranker_loader=reranker.load_reranker, dataset="aldermere", repetitions=3):
    """Evaluate baseline and cross-encoder against the exact same frozen candidate pools."""
    return _run(top_k, threshold, model_loader=model_loader, candidate_k=candidate_k, modes=[False, True],
                reranker_loader=reranker_loader, dataset=dataset, repetitions=repetitions)
