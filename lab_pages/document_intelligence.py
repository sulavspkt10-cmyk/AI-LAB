"""Document ingestion workspace."""

from hashlib import sha256
import json

import streamlit as st

from chunking import chunk_document
from document_loader import DocumentLoadError, SUPPORTED_TYPES, load_document
from embeddings import EmbeddingError, MODEL_NAME, MODEL_REVISION, generate_embeddings, load_embedding_model
from inference import InferenceError
from query_processing import STRATEGIES, process_query, retrieve_processed
from hybrid_retrieval import retrieve_mode
from model_config import MODELS
from rag import INSUFFICIENT, SYSTEM_PROMPT, generate_answer, prepare_answer
from retrieval import SearchResult
from reranker import rank_candidates, RerankerError
from vector_store import VectorStoreError, database_path, list_indexes, save_chunks


PREVIEW_LENGTH = 2000
RESULT_KEY = "document_embedding_result"


@st.cache_resource(scope="session", show_spinner=False)
def cached_embedding_model(model_name, model_revision):
    """Include the pinned model identity in Streamlit's resource cache key."""
    return load_embedding_model()


def clear_embeddings():
    st.session_state.pop(RESULT_KEY, None)


def show_document_answer(question, result):
    st.subheader("Answer from saved documents")
    st.text(f"Question: {question}")
    model = st.selectbox("Answer model", list(MODELS), format_func=lambda key: MODELS[key]["label"])
    threshold = (st.slider("Minimum cosine similarity", -1.0, 1.0, 0.35, 0.01)
                 if result.mode == "dense" else -1.0)
    try:
        prepared = prepare_answer(question, result, threshold, model)
    except ValueError as error:
        st.error(str(error))
        return
    if prepared.omitted_for_budget:
        st.write(f"Chunks omitted to fit the context window: {prepared.omitted_for_budget}")
    if not prepared.sources:
        st.info(INSUFFICIENT)
        return
    st.write(f"{len(prepared.sources)} source chunk(s) included. Generating sends your question, "
             "the included text and its source identifiers to Groq.")
    with st.expander("Augmented prompt preview"):
        st.json([{"role": "system", "content": SYSTEM_PROMPT},
                 {"role": "user", "content": prepared.prompt}])

    key = (model, prepared.prompt)
    saved = st.session_state.get("document_rag_answer")
    same_request = saved is not None and saved[0] == key
    if st.button("Send to Groq and generate answer", disabled=same_request) and not same_request:
        try:
            with st.spinner("Generating a cited answer…"):
                saved = (key, generate_answer(prepared))
            st.session_state["document_rag_answer"] = saved
        except InferenceError as error:
            st.error(str(error))
            if error.latency_seconds is not None:
                st.write(f"Generation time: {error.latency_seconds:.3f} s")
            return
    if saved is None or saved[0] != key:
        return
    answer = saved[1]
    if answer.citation_error:
        st.warning(answer.citation_error)
        with st.expander("Model response with unverified citations"):
            st.text(answer.text)
    else:
        st.text(answer.text)
        for label in answer.citations:
            hit = prepared.sources[label]
            page = f", page {hit.page_number}" if hit.page_number is not None else ""
            st.text(f"[{label}] {hit.filename}{page}, chunk {hit.chunk_id} · {hit.record_id}")
    response = answer.response
    if response:
        st.write(f"Generation time: {response.latency_seconds:.3f} s")
        for label, value in (("Input", response.input_tokens), ("Output", response.output_tokens),
                             ("Total", response.total_tokens)):
            if value is not None:
                st.write(f"{label} tokens: {value:,}")


def show_retrieval(rows):
    has_chunks = any(row["stored_chunks"] for row in rows)
    catalog = (str(database_path()), tuple((r["version"], r["stored_chunks"]) for r in rows))
    st.subheader("Document retrieval")
    with st.form("semantic_search"):
        question = st.text_input("Question")
        mode = st.selectbox("Retrieval mode", ["dense", "sparse", "hybrid"],
                            format_func=str.title)
        if mode == "hybrid":
            dense_k = st.number_input("Dense candidate limit", min_value=1, max_value=100, value=5)
            sparse_k = st.number_input("Sparse candidate limit", min_value=1, max_value=100, value=5)
            maximum = int(dense_k + sparse_k)
        else:
            candidate_k = st.number_input("Candidate top-k", min_value=1, max_value=100, value=5)
            dense_k = int(candidate_k)
            sparse_k = int(candidate_k)
            maximum = int(candidate_k)
        if mode != "dense":
            st.caption("BM25 uses exact query terms. These settings affect sparse candidates.")
            k1 = st.number_input("BM25 k1", min_value=0.01, max_value=10.0, value=1.5, step=0.1)
            b = st.number_input("BM25 b", min_value=0.0, max_value=1.0, value=0.75, step=0.05)
        else:
            k1, b = 1.5, 0.75
            st.caption("Dense candidates use embedding similarity. The cosine cutoff applies to answer evidence.")
        if mode == "hybrid":
            rrf_k = st.number_input("RRF k", min_value=1, max_value=1000, value=60)
            st.caption("Hybrid combines dense and sparse ranks with reciprocal rank fusion.")
        else:
            rrf_k = 60
        final_k = st.number_input("Final top-k", min_value=1, max_value=maximum,
                                  value=min(5, maximum))
        enabled = st.checkbox("Enable local cross-encoder reranking")
        st.caption("The cross-encoder reranks the candidate pool before final top-k selection.")
        st.markdown("#### Query Processing")
        strategy = st.selectbox("Processing strategy", STRATEGIES)
        method = st.selectbox("Processing method", ["rule", "llm"])
        lowercase = st.checkbox("Casefold normalized query")
        max_queries = st.number_input("Maximum generated queries", min_value=1, max_value=10, value=3)
        max_terms = st.number_input("Maximum expansion terms", min_value=0, max_value=10, value=2)
        coverage = st.checkbox("Preserve one candidate per subquery when possible")
        submitted = st.form_submit_button("Search saved chunks", disabled=not has_chunks)
        preview = st.form_submit_button("Preview processed queries")
    if not has_chunks:
        st.caption("Save a document with embeddings to enable search.")
    processing_key = (question, strategy, method, lowercase, int(max_queries), int(max_terms))
    if preview or submitted:
        if not question.strip():
            st.info("Enter a question to search the saved documents.")
            return
        cached = st.session_state.get("document_processed_query")
        processing_reused = cached is not None and cached[0] == processing_key
        if not processing_reused:
            processed = process_query(question, strategy, method, max_queries=int(max_queries),
                                      max_expansion_terms=int(max_terms), lowercase=lowercase)
            st.session_state["document_processed_query"] = (processing_key, processed)
        else:
            processed = cached[1]
    if submitted:
        st.session_state.pop("document_rag_search", None)
        st.session_state.pop("document_rag_answer", None)
        if not question.strip():
            st.info("Enter a question to search the saved documents.")
            return
        try:
            with st.spinner("Searching saved chunks…"):
                query_search = retrieve_processed(
                    processed, mode=mode, dense_k=int(dense_k), sparse_k=int(sparse_k),
                    k1=float(k1), b=float(b), rrf_k=int(rrf_k), final_k=int(final_k),
                    reranking=enabled, coverage=coverage,
                    processing_reused=processing_reused,
                    model_loader=lambda: cached_embedding_model(MODEL_NAME, MODEL_REVISION))
            result = query_search.final
            st.session_state["document_query_search"] = query_search
            st.session_state["document_ranking"] = (query_search.candidates.hits, None, False)
            st.session_state["document_rag_search"] = (catalog, question, result)
        except (ValueError, EmbeddingError, VectorStoreError, RerankerError) as error:
            st.error(str(error))
            return
    search = st.session_state.get("document_rag_search")
    cached = st.session_state.get("document_processed_query")
    if cached is not None and cached[0] == processing_key:
        processed = cached[1]
        st.write("Original question", processed.original_query)
        st.write("Processed queries", list(processed.generated_queries))
        st.caption(f"Processing: {processed.latency_seconds * 1000:.2f} ms · API requests: "
                   f"{processed.api_request_count} · Processing tokens: {processed.total_tokens}")
        for warning in processed.warnings:
            st.warning(warning)
    if search is None or search[0] != catalog or search[2].mode != mode:
        return
    _, question, result = search
    original, ranking, enabled = st.session_state.get("document_ranking", (result.hits, None, False))
    query_search = st.session_state.get("document_query_search")
    if query_search and query_search.processed.original_query == question:
        st.caption(f"Candidates: {len(query_search.candidates.hits)} · Final: {len(result.hits)} · "
                   f"Retrieval: {query_search.retrieval_seconds:.3f} s · "
                   f"End to end: {query_search.end_to_end_seconds:.3f} s")
        for warning in query_search.warnings:
            st.warning(warning)
        with st.expander("Per-query results and provenance"):
            for index, row in enumerate(query_search.per_query):
                st.write(f"{index + 1}. {query_search.processed.generated_queries[index]}")
                st.write([hit.record_id for hit in row.hits])
            st.json({key: [i + 1 for i in value] for key, value in query_search.provenance.items()})
    with st.expander("Technical retrieval details"):
        reranked = ({row.hit.record_id: (position, row.score)
                     for position, row in enumerate(ranking.scores, 1)} if enabled and ranking else {})
        st.dataframe([dict(candidate_rank=i, id=hit.record_id, filename=hit.filename,
                           page=hit.page_number, chunk=hit.chunk_id,
                           dense_rank=hit.dense_rank or (i if result.mode == "dense" else None),
                           cosine=hit.similarity if result.mode == "dense" or hit.dense_rank else None,
                           sparse_rank=hit.sparse_rank or (i if result.mode == "sparse" else None),
                           bm25=hit.bm25_score, rrf=hit.rrf_score,
                           reranked_position=reranked.get(hit.record_id, (None, None))[0],
                           cross_encoder_score=reranked.get(hit.record_id, (None, None))[1],
                           source_metadata=json.dumps(hit.metadata, sort_keys=True),
                           text=hit.text)
                      for i, hit in enumerate(original, 1)], hide_index=True)
        if enabled:
            st.write(f"Reranking latency {ranking.elapsed_seconds * 1000:.2f} ms")
    st.caption(f"Retrieval time: {result.elapsed_seconds:.3f} s")
    if result.skipped_versions:
        st.caption(f"Skipped {result.skipped_versions} incomplete or incompatible index version(s).")
    if not result.hits:
        st.info("No matching chunks in compatible saved indexes.")
    for rank, hit in enumerate(result.hits, 1):
        page = str(hit.page_number) if hit.page_number is not None else "N/A (TXT)"
        score = (f"Cosine similarity {hit.similarity:.4f}" if result.mode == "dense"
                 else f"BM25 {hit.bm25_score:.4f}" if result.mode == "sparse"
                 else f"RRF {hit.rrf_score:.4f}")
        st.text(f"Rank {rank} | {score} | {hit.filename} | Page {page}")
        st.text(f"Chunk {hit.chunk_id} | ID {hit.record_id}")
        st.code(hit.text, language=None, wrap_lines=True)
    show_document_answer(question, result)


def show_vector_database():
    st.subheader("Vector database")
    try:
        rows = list_indexes()
    except VectorStoreError as error:
        st.error(f"Database unavailable. {error}")
        return
    path = database_path()
    status = "Connected" if path.exists() else "Ready for first save"
    st.caption(f"{status} · {path}")
    st.write(f"Total stored chunks: {sum(row['stored_chunks'] for row in rows):,}")
    if rows:
        st.dataframe([{"Filename": row["filename"], "Index version": row["version"][:12],
                       "Model": row["model"], "Revision": row["model_revision"],
                       "Chunk size": row["chunk_size"], "Overlap": row["overlap"],
                       "Stored chunks": row["stored_chunks"],
                       "Status": "Saved" if row["stored_chunks"] == row["expected_chunks"]
                       else "Incomplete — save again"} for row in rows], hide_index=True)
    else:
        st.write("No saved documents.")
    show_retrieval(rows)


def show_embeddings(chunks, selected, source_digest, size, overlap):
    st.subheader("Local embeddings")
    st.caption(f"Model: {MODEL_NAME} | Device: CPU")
    batch_size = st.number_input("Chunks per batch", min_value=1, max_value=128, value=16)
    identity = (chunks[0].filename, source_digest, size, overlap, MODEL_NAME, MODEL_REVISION)
    if st.button("Generate embeddings"):
        clear_embeddings()
        try:
            with st.spinner("Loading the local model and embedding chunks…"):
                model = cached_embedding_model(MODEL_NAME, MODEL_REVISION)
                result = generate_embeddings(chunks, model, batch_size)
                st.session_state[RESULT_KEY] = (identity, result)
        except EmbeddingError as error:
            st.error(str(error))
    saved = st.session_state.get(RESULT_KEY)
    if not isinstance(saved, tuple) or saved[0] != identity:
        return
    result = saved[1]
    count, dimensions = result.vectors.shape
    count_col, dim_col, time_col = st.columns(3)
    count_col.metric("Embeddings generated", count)
    dim_col.metric("Vector dimensions", dimensions)
    time_col.metric("Processing time", f"{result.elapsed_seconds:.3f} s")
    st.caption(f"Processing time includes token checks and CPU inference. "
               f"The model accepts up to {result.token_limit} tokens per chunk.")
    st.write(f"Embedding values for chunk {selected}")
    st.json(result.vectors[selected - 1].tolist())
    if st.button("Save to Vector Database"):
        try:
            added = save_chunks(chunks, result, source_digest, size, overlap)
            st.success("Document version saved." if added else "This version is already saved.")
        except VectorStoreError as error:
            st.error(str(error))


@st.fragment
def show_chunking(document, source_digest):
    st.subheader("Interactive document chunking")
    size_col, overlap_col = st.columns(2)
    size = size_col.number_input("Chunk size (words)", min_value=1, value=200, step=1,
                                 on_change=clear_embeddings)
    overlap = overlap_col.number_input("Overlap (words)", min_value=0, max_value=size - 1,
                                       value=min(40, size - 1), step=1, key="document_overlap",
                                       on_change=clear_embeddings)
    chunks = chunk_document(document, size, overlap)
    total_col, step_col = st.columns(2)
    total_col.metric("Total chunks", len(chunks))
    step_col.metric("Step size (words)", size - overlap)
    if not chunks:
        st.caption("There are no words to chunk.")
        show_vector_database()
        return

    selected = st.number_input("Preview chunk ID", min_value=1, max_value=len(chunks),
                               value=1, step=1, key="document_chunk_id")
    chunk = chunks[selected - 1]
    page = f" | Page {chunk.page_number}" if chunk.page_number is not None else ""
    st.text(f"{chunk.filename}{page} | Chunk {chunk.chunk_id} | "
            f"Words {chunk.start_word}–{chunk.end_word} | {chunk.word_count} words")
    preview = chunk.text
    st.code(preview[:PREVIEW_LENGTH], language=None, wrap_lines=True)
    if len(preview) > PREVIEW_LENGTH:
        st.caption(f"Showing the first {PREVIEW_LENGTH:,} characters of this chunk.")
    show_embeddings(chunks, selected, source_digest, size, overlap)
    show_vector_database()


def show_document_intelligence():
    st.title("Document Intelligence")
    upload = st.file_uploader("Upload a PDF or TXT file", type=SUPPORTED_TYPES,
                              on_change=clear_embeddings)
    if upload is None:
        clear_embeddings()
        show_vector_database()
        return
    try:
        document = load_document(upload.name, upload.getvalue())
    except DocumentLoadError as error:
        st.error(str(error))
        show_vector_database()
        return

    st.text(f"Filename: {document.filename}")
    metrics = [("File size", f"{document.size_bytes:,} bytes")]
    if document.page_count is not None:
        metrics.append(("Pages", f"{document.page_count:,}"))
    metrics.extend([("Words", f"{document.word_count:,}"),
                    ("Characters", f"{document.character_count:,}")])
    for column, (label, value) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value)

    st.subheader("Extracted text preview")
    if not document.text.strip():
        message = ("This PDF has no extractable text. Scanned pages may need OCR."
                   if document.pages else "This file contains only whitespace.")
        st.info(message)
    else:
        st.code(document.text[:PREVIEW_LENGTH], language=None, wrap_lines=True)
        if document.character_count > PREVIEW_LENGTH:
            st.caption(f"Showing the first {PREVIEW_LENGTH:,} of {document.character_count:,} characters.")
    show_chunking(document, sha256(upload.getbuffer()).hexdigest())


show_document_intelligence()
