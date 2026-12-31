"""Optional extractive context preparation for the existing RAG answer path."""

from dataclasses import dataclass
from dataclasses import replace
import json
import re
from time import perf_counter

import numpy as np

from embeddings import embed_question
from retrieval import Hit
from vector_store import PREFIX, database_path, open_store


ORDERINGS = ("relevance", "ascending", "boundary")
CONFLICT = re.compile(r"\b\d+(?:[./:-]\d+)*\b|\b(?:not|no|never|except|without|only|unless)\b", re.I)
QUALIFIER = re.compile(r"\b(?:however|but|although|whereas|except|unless)\b", re.I)
SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+|$)", re.S)


@dataclass(frozen=True)
class ContextOptions:
    deduplicate_ids: bool = False
    deduplicate_text: bool = False
    semantic_deduplication: bool = False
    semantic_threshold: float = 0.98
    compression: bool = False
    compression_threshold: float = 0.35
    retrieval_token_budget: int | None = None
    reserved_output_tokens: int | None = None
    safety_margin: int = 512
    ordering: str = "relevance"
    history: tuple[str, ...] = ()


def estimated_tokens(text: str) -> int:
    """Estimate tokens as UTF-8 bytes: len(text.encode('utf-8')).

    Byte count is an upper-bound heuristic for many byte-based tokenizers, not
    an exact provider token count. Chat templates and provider accounting vary.
    """
    return len(text.encode("utf-8"))


def order_context(hits: list[Hit], strategy: str) -> list[Hit]:
    if strategy not in ORDERINGS:
        raise ValueError("Choose a supported context ordering strategy.")
    ordered = list(hits)
    if strategy == "ascending":
        return ordered[::-1]
    if strategy == "boundary":
        return ordered[::2] + ordered[1::2][::-1]
    return ordered


def stored_vectors(hits: list[Hit]) -> dict[str, np.ndarray]:
    """Read saved Chroma vectors by stable ID; never regenerate embeddings."""
    groups = {}
    for hit in hits:
        version = hit.metadata.get("index_version")
        if not version:
            raise ValueError("Semantic deduplication requires saved chunk versions.")
        groups.setdefault(version, []).append(hit.record_id)
    vectors = {}
    with open_store(database_path()) as client:
        for version, ids in groups.items():
            rows = client.get_collection(PREFIX + version, embedding_function=None).get(
                ids=ids, include=["embeddings"])
            vectors.update(zip(rows["ids"], rows["embeddings"], strict=True))
    if any(hit.record_id not in vectors for hit in hits):
        raise ValueError("A saved chunk embedding was unavailable.")
    return vectors


def _safe_semantic_pair(left: Hit, right: Hit) -> bool:
    if CONFLICT.findall(left.text.casefold()) != CONFLICT.findall(right.text.casefold()):
        return False
    a, b = set(re.findall(r"\w+", left.text.casefold())), set(re.findall(r"\w+", right.text.casefold()))
    return bool(a | b) and len(a & b) / len(a | b) >= 0.8


def deduplicate_context(hits: list[Hit], *, ids=False, exact=False, semantic=False,
                        threshold=0.98, vectors=None):
    if not 0 <= threshold <= 1:
        raise ValueError("Semantic threshold must be between zero and one.")
    started = perf_counter()
    if semantic and hits and vectors is None:
        vectors = stored_vectors(hits)
    retained, provenance = [], {}
    for hit in hits:
        duplicate = None
        for prior in retained:
            if ((ids and hit.record_id == prior.record_id)
                    or (exact and hit.text == prior.text)):
                duplicate = prior
                break
            if semantic and _safe_semantic_pair(hit, prior):
                a, b = np.asarray(vectors[hit.record_id]), np.asarray(vectors[prior.record_id])
                norm = np.linalg.norm(a) * np.linalg.norm(b)
                if norm and float(np.dot(a, b) / norm) >= threshold:
                    duplicate = prior
                    break
        if duplicate is None:
            retained.append(hit)
            provenance[hit.record_id] = [hit.record_id]
        else:
            provenance[duplicate.record_id].append(hit.record_id)
    original_tokens = sum(estimated_tokens(hit.text) for hit in hits)
    final_tokens = sum(estimated_tokens(hit.text) for hit in retained)
    return retained, dict(original_count=len(hits), retained_count=len(retained),
                          removed=len(hits) - len(retained), token_savings=original_tokens-final_tokens,
                          provenance=provenance, latency_seconds=perf_counter()-started)


def compress_context(hits: list[Hit], question: str, model, *, threshold=0.35):
    """Keep verbatim relevant sentences; preserve uncertain or qualified passages."""
    if not 0 <= threshold <= 1:
        raise ValueError("Compression threshold must be between zero and one.")
    started = perf_counter()
    eligible = []
    for index, hit in enumerate(hits):
        if CONFLICT.search(hit.text) or QUALIFIER.search(hit.text):
            continue
        spans = [(match.start(), match.end(), match.group().strip())
                 for match in SENTENCE.finditer(hit.text) if match.group().strip()]
        if len(spans) < 2:
            continue
        if any(len(model.tokenizer(sentence, add_special_tokens=True, truncation=False)["input_ids"])
               > model.max_seq_length for _, _, sentence in spans):
            continue
        eligible.append((index, spans))
    result = list(hits)
    if eligible:
        sentences = [sentence for _, spans in eligible for _, _, sentence in spans]
        query_vector = np.asarray(embed_question(question, model), dtype=float)
        values = np.asarray(model.encode(sentences, batch_size=16, convert_to_numpy=True,
                                         show_progress_bar=False, device="cpu"), dtype=float)
        cursor = 0
        for index, spans in eligible:
            scores = []
            for _ in spans:
                vector = values[cursor]
                cursor += 1
                denominator = np.linalg.norm(query_vector) * np.linalg.norm(vector)
                scores.append(float(np.dot(query_vector, vector) / denominator) if denominator else 0.0)
            chosen = [span for span, score in zip(spans, scores, strict=True) if score >= threshold]
            if not chosen or len(chosen) == len(spans):
                continue
            hit = hits[index]
            text = "\n".join(hit.text[start:end].strip() for start, end, _ in chosen)
            base = hit.metadata.get("start_char")
            metadata = dict(hit.metadata, context_spans=[
                [start + base, end + base] if base is not None else [start, end]
                for start, end, _ in chosen],
                context_span_basis="source" if base is not None else "chunk")
            result[index] = replace(hit, text=text, metadata=metadata)
    original_tokens = sum(estimated_tokens(hit.text) for hit in hits)
    compressed_tokens = sum(estimated_tokens(hit.text) for hit in result)
    savings = original_tokens - compressed_tokens
    return result, dict(original_tokens=original_tokens, compressed_tokens=compressed_tokens,
                        tokens_saved=savings,
                        percentage_reduction=(100 * savings / original_tokens if original_tokens else 0.0),
                        latency_seconds=perf_counter()-started)


def evidence_entry(label: str, hit: Hit) -> str:
    return json.dumps(dict(id=label, record_id=hit.record_id, filename=hit.filename,
                           page=hit.page_number, chunk=hit.chunk_id, text=hit.text),
                      ensure_ascii=False, separators=(",", ":"))


def select_budgeted_context(hits: list[Hit], *, prefix: str, system_prompt: str,
                            context_window: int, max_input_tokens: int | None,
                            output_tokens: int, retrieval_budget: int | None,
                            safety_margin: int, chat_overhead: int):
    if (type(output_tokens) is not int or output_tokens < 1
            or type(safety_margin) is not int or safety_margin < 0
            or retrieval_budget is not None and (type(retrieval_budget) is not int or retrieval_budget < 0)):
        raise ValueError("Invalid output reserve, retrieval budget or safety margin.")
    overhead = (estimated_tokens(prefix + "]}") + estimated_tokens(system_prompt)
                + chat_overhead + safety_margin)
    input_limit = min(context_window - output_tokens,
                      max_input_tokens if max_input_tokens is not None else context_window)
    available = max(0, input_limit - overhead)
    if retrieval_budget is not None:
        available = min(available, retrieval_budget)
    selected, spent, omitted = [], 0, 0
    skipped_ids = []
    for hit in hits:
        label = f"S{len(selected)+1}"
        cost = estimated_tokens(evidence_entry(label, hit)) + int(bool(selected))
        if cost <= available - spent:
            selected.append(hit)
            spent += cost
        else:
            omitted += 1
            skipped_ids.append(hit.record_id)
    return selected, dict(available_tokens=available, selected_tokens=spent,
                          remaining_tokens=available-spent, omitted=omitted,
                          selected_ids=[hit.record_id for hit in selected],
                          skipped_ids=skipped_ids,
                          counting_method="estimated UTF-8 bytes (1 byte = 1 estimated token)",
                          warning=("No safe retrieval context budget remains." if available == 0
                                   else "No retrieved chunk fits the safe context budget."
                                   if hits and not selected else None))
