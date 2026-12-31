"""Streamlit page for local retrieval experiments."""

import sqlite3

import streamlit as st

from comparative_benchmark import CONFIGURATIONS, run_configurations
from context_benchmark import CONFIGURATIONS as CONTEXT_CONFIGURATIONS, run_context_benchmark
from database import (get_rag_benchmark_results, list_rag_benchmarks, save_rag_benchmarks,
                      load_query_transformations, save_query_transformations)
from query_processing import STRATEGIES
from query_benchmark import run_query_benchmark
from embeddings import EmbeddingError
from inference import InferenceError
from model_config import MODELS, DEFAULT_MODEL
from rag_evaluation import run_benchmark, run_comparison
from benchmark_datasets import DATASETS
from reranker import RerankerError
from vector_store import VectorStoreError


def summary_row(run):
    config, scores = run["config"], run["summary"]
    if config.get("benchmark_family") == "context":
        return {"Run (UTC)": run["timestamp"], "Dataset": config["dataset"],
                "Configuration": config["label"], "Mode": config["retrieval_mode"],
                "Generation": config["generation"], "Precision@K": scores["retrieval_precision"],
                "Recall@K": scores["retrieval_recall"], "MRR@K": scores["retrieval_mrr"],
                "Evidence retention": scores["evidence_retention"],
                "Relevant evidence lost": scores["relevant_evidence_lost"],
                "Original context tokens (est.)": scores["original_context_tokens"],
                "Final context tokens (est.)": scores["final_context_tokens"],
                "Token reduction %": scores["percentage_token_reduction"],
                "Optimisation (ms)": scores["optimisation_ms"],
                "End to end (ms)": scores["end_to_end_ms"],
                "Strict answer match": scores["generation_accuracy"],
                "Citation validity": scores["citation_validity"],
                "API requests": scores["api_requests"],
                "Provider input tokens": scores["provider_input_tokens"],
                "Provider output tokens": scores["provider_output_tokens"]}
    if config.get("metric_version", 0) >= 5:
        return {"Run (UTC)": run["timestamp"], "Dataset": config["dataset"],
                "Configuration": config["query_strategy"], "Mode": config["retrieval_mode"],
                "Processing": config["transformation_source"],
                "Returned precision population": config.get("returned_precision_population",
                                                        "all nonempty questions (historical)"),
                "Precision@K": scores["precision"], "Recall@K": scores["recall"],
                "MRR@K": scores["mrr"], "Returned precision": scores["returned_precision"],
                "Candidate recall": scores["candidate_recall"],
                "Unsupported rate": scores["unsupported_rate"],
                "Processing (ms)": scores["mean_processing_ms"],
                "Retrieval (ms)": scores["mean_retrieval_ms"],
                "End to end (ms)": scores["mean_end_to_end_ms"],
                "API requests": scores["api_requests"], "Processing tokens": scores["processing_tokens"]}
    timing = ("Warm direct end-to-end (v2)" if config.get("timing_version") == 2
              else "Legacy warm end-to-end (v1)" if scores.get("mean_end_to_end_latency_ms") is not None
              else "Historical component timing only")
    return {"Run (UTC)": run["timestamp"], "Dataset": config["dataset"], "K": config["top_k"],
            "Configuration": config.get("label", "Dense + reranking" if config.get("reranking") else "Dense"),
            "Dense threshold": (config["threshold"] if config.get("retrieval_mode", "dense")
                                in ("dense", "hybrid") else None),
            "Candidate K": config.get("candidate_k", config["top_k"]
                                      if config.get("metric_version", 0) < 4 else None),
            "Dense branch K": config.get("dense_k"), "Sparse branch K": config.get("sparse_k"),
            "Fused limit": config.get("fused_limit"),
            "Reranking": config.get("reranking", False), "Precision@K": scores["precision"],
            "Recall@K": scores["recall"], "MRR@K": scores["mrr"],
            "Returned precision": scores.get("returned_precision"),
            "Returned precision n": scores.get("returned_precision_denominator"),
            "Mean returned": scores.get("mean_returned_count"),
            "Mean candidate pool": scores.get("mean_candidate_count"),
            "Unsupported rate": scores["unsupported_rate"],
            "Mean embedding + vector search latency (ms)": (
                scores["mean_latency_ms"] if config.get("timing_version") != 2 else None),
            "Mean retrieval-stage latency (ms)": (
                scores["mean_latency_ms"] if config.get("timing_version") == 2 else None),
            "Mean reranking latency (ms)": scores.get("mean_reranking_ms", 0),
            "Estimated combined latency (ms)": scores.get("estimated_combined_latency_ms"),
            "Mean end-to-end retrieval latency (ms)": scores.get("mean_end_to_end_latency_ms"),
            "Candidate recall": scores.get("candidate_recall"),
            "Hard-negative rate": scores.get("hard_negative_rate"),
            "Timing definition": timing, "Comparison": config.get("comparison_id")}


st.title("RAG Benchmarking")
st.write("Choose a fixed corpus and compare retrieval settings. Each source passage uses a single "
         "64-word window with zero overlap.")
dataset = st.radio("Benchmark dataset", list(DATASETS), format_func=lambda key: DATASETS[key][0])
with st.expander("Earlier dense benchmark"):
    with st.form("rag_benchmark"):
        k = st.number_input("Final top-k", min_value=1, value=3, step=1)
        candidate_k = st.number_input("Candidate top-k", min_value=int(k), value=max(8, int(k)), step=1)
        enabled = st.checkbox("Enable local cross-encoder reranking")
        threshold = st.slider("Minimum cosine similarity", -1.0, 1.0, 0.3, step=0.01)
        repetitions = st.number_input("Warm latency repetitions", min_value=1, max_value=10, value=3)
        submitted = st.form_submit_button("Run benchmark")
        compare = st.form_submit_button("Compare baseline and reranking")

with st.form("comparative_benchmark"):
    st.subheader("Comparative retrieval benchmark")
    selected_configs = st.multiselect("Configurations", list(CONFIGURATIONS),
                                      default=list(CONFIGURATIONS),
                                      format_func=lambda key: CONFIGURATIONS[key][0])
    dense_k = st.number_input("Dense candidate top-k", min_value=1, value=8)
    sparse_k = st.number_input("Sparse candidate top-k", min_value=1, value=8)
    fused_limit = st.number_input("Fused candidate limit", min_value=1, value=12)
    final_k = st.number_input("Comparison final top-k", min_value=1, value=3)
    dense_threshold = st.slider("Comparison dense cosine threshold", -1.0, 1.0, 0.3, 0.01)
    bm25_k1 = st.number_input("BM25 k1", min_value=0.01, max_value=10.0, value=1.5)
    bm25_b = st.number_input("BM25 b", min_value=0.0, max_value=1.0, value=0.75)
    rrf_k = st.number_input("RRF k", min_value=1, value=60)
    timing_repetitions = st.number_input("Comparison timing repetitions", min_value=1,
                                         max_value=10, value=3)
    st.caption("Branch top-k values bound each retrieval list. The fused limit bounds the unique "
               "hybrid pool. The cosine threshold filters dense branch candidates only.")
    run_selected = st.form_submit_button("Run selected configurations")
    run_all = st.form_submit_button("Run all configurations")

with st.form("query_processing_benchmark"):
    st.subheader("Query processing benchmark")
    query_strategies = st.multiselect("Processing strategies", STRATEGIES, default=["original"])
    query_mode = st.selectbox("Processing benchmark retrieval mode", ["dense", "sparse", "hybrid"])
    query_method = st.selectbox("Processing benchmark method", ["rule", "llm"])
    query_smoke = st.checkbox("Smoke test: first five questions")
    reuse_transforms = st.checkbox("Reuse saved query transformations")
    run_query = st.form_submit_button("Run query processing benchmark")

with st.form("context_optimisation_benchmark"):
    st.subheader("Context optimisation benchmark")
    context_configs = st.multiselect("Context configurations", list(CONTEXT_CONFIGURATIONS),
                                     default=["baseline", "combined"],
                                     format_func=lambda key: CONTEXT_CONFIGURATIONS[key][0])
    context_mode = st.selectbox("Context benchmark retrieval mode", ["dense", "sparse", "hybrid"])
    context_smoke = st.checkbox("Context smoke test: first three questions", value=True)
    context_k = st.number_input("Context final K", min_value=1, value=3)
    context_candidates = st.number_input("Context candidate K", min_value=1, value=8)
    context_answer_model = st.selectbox("Context benchmark answer model", list(MODELS),
                                        index=list(MODELS).index(DEFAULT_MODEL),
                                        format_func=lambda key: MODELS[key]["label"])
    run_context_only = st.form_submit_button("Run retrieval-only context benchmark")
    run_context_generation = st.form_submit_button("Run live generation context benchmark")
    st.caption("The live generation button sends one answer request per configuration and question. "
               "Retrieval candidates are frozen across configurations for each question. "
               "Context token counts are UTF-8 byte estimates; provider usage appears only for live generation.")

if run_context_only or run_context_generation:
    try:
        with st.spinner("Running controlled context benchmark…"):
            context_runs = run_context_benchmark(context_configs, dataset=dataset, mode=context_mode,
                                                 top_k=int(context_k), candidate_k=int(context_candidates),
                                                 smoke=context_smoke, generation=run_context_generation,
                                                 explicit_generation=run_context_generation,
                                                 answer_model=context_answer_model)
            save_rag_benchmarks(context_runs)
            st.session_state["rag_inspect"] = context_runs[-1]["id"]
    except (EmbeddingError, VectorStoreError, InferenceError, ValueError, sqlite3.Error) as error:
        st.error(str(error))

if run_query:
    try:
        cached = load_query_transformations() if reuse_transforms else None
        with st.spinner("Running retrieval-only query benchmark…"):
            query_runs, transforms = run_query_benchmark(
                query_strategies, dataset=dataset, mode=query_mode, method=query_method,
                smoke=query_smoke, cached=cached)
            save_rag_benchmarks(query_runs)
            save_query_transformations(transforms)
            st.session_state["rag_inspect"] = query_runs[-1]["id"]
    except (EmbeddingError, VectorStoreError, ValueError, sqlite3.Error) as error:
        st.error(str(error))

if submitted or compare:
    try:
        with st.spinner("Searching the benchmark collection…"):
            options = dict(candidate_k=candidate_k, dataset=dataset, repetitions=repetitions)
            if compare:
                completed = run_comparison(k, threshold, **options)
            else:
                completed = [run_benchmark(k, threshold, reranking=enabled, **options)]
            save_rag_benchmarks(completed)
            st.session_state["rag_inspect"] = completed[-1]["id"]
    except (EmbeddingError, VectorStoreError, RerankerError, ValueError, sqlite3.Error) as error:
        st.error(str(error))

if run_selected or run_all:
    try:
        options = dict(dataset=dataset, top_k=int(final_k), dense_k=int(dense_k),
                       sparse_k=int(sparse_k), fused_limit=int(fused_limit),
                       threshold=float(dense_threshold), k1=float(bm25_k1),
                       b=float(bm25_b), rrf_k=int(rrf_k),
                       repetitions=int(timing_repetitions))
        with st.spinner("Measuring local retrieval configurations…"):
            completed = run_configurations(None if run_all else selected_configs, **options)
            save_rag_benchmarks(completed)
            st.session_state["rag_inspect"] = completed[-1]["id"]
            st.session_state["rag_comparison"] = completed[-1]["config"]["comparison_id"]
    except (EmbeddingError, VectorStoreError, RerankerError, ValueError, sqlite3.Error) as error:
        st.error(str(error))

st.subheader("Saved runs")
runs = list_rag_benchmarks()
if not runs:
    st.info("Run the benchmark to see retrieval scores and compare settings.")
    st.stop()

st.caption("Compare runs below. Precision uses K even when fewer chunks qualify. Recall measures "
           "the fraction of labelled passages found. MRR averages the reciprocal rank of the first "
           "relevant hit (zero for a miss). These averages cover answerable questions. Unsupported "
           "rate is the fraction of unanswerable questions with any qualifying hit.")
st.dataframe([summary_row(run) for run in runs], hide_index=True)
by_id = {r["id"]: r for r in runs}
selected = st.selectbox("Inspect a run", list(by_id), key="rag_inspect",
                        format_func=lambda key: by_id[key]["timestamp"])
selected_config = by_id[selected]["config"]
with st.expander("Saved configuration"):
    st.json(by_id[selected]["config"])
rows = get_rag_benchmark_results(selected)
if selected_config.get("benchmark_family") == "context":
    st.dataframe([{"Question": row["question"], "Precision@K": row["retrieval_precision"],
                   "Recall@K": row["retrieval_recall"], "MRR": row["retrieval_mrr"],
                   "Evidence retention": row["evidence_retention"],
                   "Evidence lost": row["relevant_evidence_lost"],
                   "Original tokens (est.)": row["original_context_tokens"],
                   "Final tokens (est.)": row["final_context_tokens"],
                   "Optimisation (ms)": row["optimisation_ms"],
                   "End to end (ms)": row["end_to_end_ms"],
                   "API requests": row["api_requests"]} for row in rows], hide_index=True)
    st.caption("Evidence retention requires the labelled verbatim excerpt to survive in the "
               "supplied text, including after compression. It may miss valid paraphrased or "
               "partial evidence. Strict answer match is a literal expected-answer substring "
               "check, not semantic accuracy. Citation validity checks citation IDs, not factual "
               "faithfulness; faithfulness remains unevaluated. Retrieval-only runs make no answer "
               "API requests. End-to-end time is measured retrieval plus optimisation plus generation "
               "where enabled; model/index setup is excluded. Existing records retain their versions.")
    for row in rows:
        with st.expander(row["question"]):
            st.json(row)
    st.stop()
if selected_config.get("metric_version", 0) >= 5:
    st.dataframe([{"Question": row["question"], "Generated queries": row["generated_queries"],
                   "Precision@K": row["precision"], "Returned precision": row["returned_precision"],
                   "Recall@K": row["recall"], "MRR": row["reciprocal_rank"],
                   "Candidate recall": row["candidate_recall"],
                   "Processing (ms)": row["processing_ms"], "Retrieval (ms)": row["retrieval_ms"],
                   "End to end (ms)": row["end_to_end_ms"], "API requests": row["api_requests"],
                   "Processing tokens": row["processing_tokens"]} for row in rows], hide_index=True)
    st.caption("Retrieval only. No final answer API calls. Cached transformations report zero live "
               "processing latency and requests; their original creation cost is not included.")
    if selected_config.get("metric_version") == 5:
        st.caption("Historical v5 returned precision averages all nonempty questions, including "
                   "unanswerable questions. Its precision@K averages answerable questions only.")
    else:
        st.caption("Returned precision averages answerable questions with at least one final result. "
                   "It is undefined for an empty final list; unanswerable questions are measured "
                   "by unsupported retrieval rate.")
    st.stop()
st.dataframe([{"Question": r["question"], "Precision@K": r["precision"],
               "Returned precision": r.get("returned_precision"),
               "Recall@K": "N/A" if r["recall"] is None else f'{r["recall"]:.3f}',
               "Reciprocal rank": r["reciprocal_rank"],
               "Returned": r.get("returned_count", len(r["hits"])),
               "Candidate pool": r.get("candidate_count", len(r.get("candidates", r["hits"]))),
               "Dense branch": r.get("dense_candidate_count"),
               "Sparse branch": r.get("sparse_candidate_count"),
               "Unique before limit": r.get("unique_before_limit_count"),
               "Unsupported candidates": r["unsupported_candidates"],
               "Embedding + vector search latency (ms)": (
                   r["latency_ms"] if selected_config.get("timing_version") != 2 else None),
               "Retrieval-stage latency (ms)": (
                   r["latency_ms"] if selected_config.get("timing_version") == 2 else None),
               "End-to-end retrieval latency (ms)": r.get("end_to_end_latency_ms"),
               "Category": r.get("category"), "Difficulty": r.get("difficulty"),
               "Answerable": r.get("answerable", r["recall"] is not None), "Candidate recall": r.get("candidate_recall"),
               "Hard negative returned": r.get("hard_negative_hit")}
              for r in rows], hide_index=True)
if by_id[selected]["summary"].get("by_category"):
    st.write("Performance by question category")
    st.dataframe([dict(category=cat, **values)
                  for cat, values in by_id[selected]["summary"]["by_category"].items()], hide_index=True)
if selected_config.get("metric_version", 0) >= 4:
    st.caption("Candidate recall uses the pool after the dense branch threshold and fused limit. "
               "Hard-negative rate covers answerable questions. Blank values are undefined. "
               "End-to-end samples time retrieval, fusion, reranking and final selection together. "
               "The model and index are warmed before timing.")
else:
    st.caption("Historical dense run. Candidate recall was measured before threshold filtering. "
               "Estimated combined latency sums separate averages. Historical end-to-end values "
               "use the earlier warm timing method where available.")
for row in rows:
    with st.expander(row["question"]):
        st.write("Ground-truth positions and measured latency samples")
        st.json(dict(positions=row.get("relevant_positions", {}),
                     retrieval_ms=row.get("retrieval_latency_samples_ms", [row["latency_ms"]]),
                     dense_ms=row.get("dense_latency_samples_ms", []),
                     sparse_ms=row.get("sparse_latency_samples_ms", []),
                     fusion_ms=row.get("fusion_latency_samples_ms", []),
                      reranking_ms=row.get("reranking_latency_samples_ms", []),
                      end_to_end_ms=row.get("end_to_end_latency_samples_ms")))
        st.write("Labelled hard negatives", row.get("hard_negative_passages", []))
        st.write(row.get("hard_negative_reason", ""))
        st.write(f"Reranking latency {row.get('reranking_ms', 0):.2f} ms")
        st.write("Original candidate ranking")
        if selected_config.get("metric_version", 0) >= 4:
            reranked_positions = {entry["hit"]["record_id"]: (index, entry["score"])
                                  for index, entry in enumerate(row.get("reranked", []), 1)}
            st.dataframe([dict(rank=index, id=hit["record_id"],
                               dense_rank=hit.get("dense_rank"),
                               sparse_rank=hit.get("sparse_rank"),
                               cosine=hit["similarity"] if hit.get("dense_rank") else None,
                               bm25=hit.get("bm25_score"), rrf=hit.get("rrf_score"),
                               reranked_position=reranked_positions.get(hit["record_id"], (None, None))[0],
                               reranker_score=reranked_positions.get(hit["record_id"], (None, None))[1])
                          for index, hit in enumerate(row["candidates"], 1)], hide_index=True)
        else:
            st.dataframe(row.get("candidates", row["hits"]), hide_index=True)
        if row.get("reranked"):
            st.write("Cross-encoder ranking ? raw relevance logits")
            st.dataframe([dict(rank=i, original_rank=r["original_rank"], score=r["score"],
                               **r["hit"]) for i, r in enumerate(row["reranked"], 1)], hide_index=True)
        st.write("Expected answer", row["expected_answer"] or "Unanswerable from this corpus")
        for key, passage in row["sources"].items():
            st.write(f"Labelled source · {key}", passage)
        if not row["hits"]:
            st.write("No chunks were returned.")
        for rank, hit in enumerate(row["hits"], 1):
            label = "relevant" if hit["record_id"] in row["sources"] else "irrelevant"
            mode = selected_config.get("retrieval_mode", "dense")
            score = (f'cosine {hit["similarity"]:.4f}' if mode == "dense"
                     else f'BM25 {hit["bm25_score"]:.4f}' if mode == "sparse"
                     else f'RRF {hit["rrf_score"]:.4f}')
            st.text(f'{rank}. {hit["filename"]} · {label} · {score}')
            st.write(hit["text"])

groups = {}
for run in runs:
    if run["config"].get("metric_version", 0) == 4:
        groups.setdefault(run["config"]["comparison_id"], []).append(run)
if groups:
    st.subheader("Configuration comparison")
    comparison_id = st.selectbox("Comparison run", list(groups), key="rag_comparison")
    compared = sorted(groups[comparison_id],
                      key=lambda run: list(CONFIGURATIONS).index(run["config"]["configuration"]))
    comparison_rows = [dict(Configuration=run["config"]["label"],
                            **{"Precision@K": run["summary"]["precision"],
                               "Recall@K": run["summary"]["recall"],
                               "MRR": run["summary"]["mrr"],
                               "Candidate recall": run["summary"]["candidate_recall"],
                               "Returned precision": run["summary"]["returned_precision"],
                               "Returned precision n": run["summary"]["returned_precision_denominator"],
                               "Unsupported rate": run["summary"]["unsupported_rate"],
                               "Hard-negative rate": run["summary"]["hard_negative_rate"],
                               "Mean returned": run["summary"]["mean_returned_count"],
                               "Mean candidate pool": run["summary"]["mean_candidate_count"],
                               "End-to-end (ms)": run["summary"]["mean_end_to_end_latency_ms"],
                               "Dense (ms)": run["summary"]["mean_dense_ms"],
                               "Sparse (ms)": run["summary"]["mean_sparse_ms"],
                               "Fusion (ms)": run["summary"]["mean_fusion_ms"],
                               "Reranking (ms)": run["summary"]["mean_reranking_ms"]})
                       for run in compared]
    st.dataframe(comparison_rows, hide_index=True)
    st.caption("Returned precision averages questions with at least one returned chunk. "
               "Its n column is the aggregation denominator. Unsupported rate measures retrieval "
               "on unanswerable questions, not generated answers.")
    st.bar_chart(comparison_rows, x="Configuration",
                 y=["Precision@K", "Recall@K", "MRR", "Candidate recall", "Returned precision"])
    st.bar_chart(comparison_rows, x="Configuration",
                 y=["Unsupported rate", "Hard-negative rate"])
    st.bar_chart(comparison_rows, x="Configuration",
                 y=["End-to-end (ms)", "Dense (ms)", "Sparse (ms)", "Fusion (ms)",
                    "Reranking (ms)"])
    st.caption("End-to-end latency is directly measured for each full warm retrieval. "
               "Model loading, corpus setup, sparse index construction and reranker loading are "
               "recorded separately in each run's saved configuration.")
    st.write("Performance by category and configuration")
    st.dataframe([dict(Configuration=run["config"]["label"], Category=category,
                       **{"Precision@K": scores["precision"], "Recall@K": scores["recall"],
                          "MRR": scores["mrr"], "Candidate recall": scores["candidate_recall"],
                          "Returned precision": scores["returned_precision"],
                          "Unsupported rate": scores["unsupported_rate"],
                          "Hard-negative rate": scores["hard_negative_rate"]})
                  for run in compared
                  for category, scores in run["summary"]["by_category"].items()], hide_index=True)
