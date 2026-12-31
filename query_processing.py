"""Conservative query transformations and provenance-aware local retrieval."""

from dataclasses import dataclass, field
import json
import re
from time import perf_counter

from hybrid_retrieval import fuse_ranked_lists, retrieve_mode
from inference import InferenceError, generate_response
from model_config import DEFAULT_MODEL
from retrieval import SearchResult
from reranker import rank_candidates
from sparse_retrieval import tokenize


STRATEGIES = ("original", "normalisation", "rewriting", "expansion", "decomposition", "multi_query")
METHODS = ("rule", "llm")
EXPANSIONS = {"tuition": ("fees",), "fees": ("tuition",), "dorm": ("housing",),
              "housing": ("residence",), "refund": ("reimbursement",),
              "latency": ("delay",), "backup": ("snapshot",),
              "lose weight": ("weight loss", "calorie deficit")}
ANCHOR = re.compile(r"\b(?:\d+(?:\.\d+)*(?:[a-zA-Z]+)?|[A-Z][A-Z0-9_]{2,}|\d{1,3}(?:\.\d{1,3}){3})\b|C\+\+|C#")
ENTITY = re.compile(r"\b[A-Z][a-z]{2,}\b")
NEGATION = re.compile(r"\b(?:not|no|never|without|except|exclude|excluding)\b", re.I)
UNRESOLVED_REFERENCE = re.compile(r"\b(?:it|they|them|this|that|these|those|former|latter)\b", re.I)
COMPARISON = re.compile(r"\b(?:differ|different|difference|compare|compared|versus|vs)\b", re.I)
QUERY_FILLER = {"a", "an", "and", "are", "can", "does", "do", "from", "how", "in", "is",
                "it", "of", "or", "the", "to", "what", "when", "where", "which", "who", "why"}


@dataclass(frozen=True)
class ProcessedQuery:
    original_query: str
    strategy: str
    generated_queries: tuple[str, ...]
    method: str
    latency_seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    api_request_count: int = 0
    warnings: tuple[str, ...] = ()
    fallback: bool = False
    information: tuple[str, ...] = ()


@dataclass(frozen=True)
class QuerySearch:
    processed: ProcessedQuery
    per_query: tuple[SearchResult, ...]
    candidates: SearchResult
    final: SearchResult
    provenance: dict[str, tuple[int, ...]]
    retrieval_seconds: float
    end_to_end_seconds: float
    warnings: tuple[str, ...] = ()


def normalize(query: str, *, lowercase: bool = False) -> str:
    """Only collapse whitespace and optionally casefold; punctuation remains intact."""
    value = " ".join(query.split())
    return value.casefold() if lowercase else value


def _unique(queries, maximum):
    result, seen = [], set()
    for item in queries:
        if not isinstance(item, str):
            raise ValueError("Generated queries must be strings.")
        value = normalize(item)
        if value and value.casefold() not in seen:
            result.append(value)
            seen.add(value.casefold())
        if len(result) == maximum:
            break
    return tuple(result)


def _anchors(query):
    values = {match.group().casefold() for match in ANCHOR.finditer(query)}
    values.update(match.group().casefold() for match in ENTITY.finditer(query)
                  if match.group().casefold() not in {"what", "which", "when", "where", "why", "how", "does", "do", "can", "please", "tell", "is", "are"})
    return values


def _safe(query, transformed):
    original_terms = set(tokenize(query))
    changed_terms = set(tokenize(transformed))
    return (all(re.search(r"(?<!\w)" + re.escape(anchor) + r"(?!\w)", transformed, re.I)
                for anchor in _anchors(query))
            and {term.casefold() for term in NEGATION.findall(query)} <= changed_terms
            and (not original_terms or bool(original_terms & changed_terms)))


def _has_anchor(value: str, anchor: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(anchor) + r"(?!\w)", value, re.I))


def _validate_decomposition(original: str, queries: tuple[str, ...]) -> None:
    """Require whole-question coverage and context in every standalone subquery."""
    anchors = _anchors(original)
    original_terms = set(tokenize(original)) - QUERY_FILLER
    combined = " ".join(queries)
    if (any(not _has_anchor(combined, anchor) for anchor in anchors)
            or not {term.casefold() for term in NEGATION.findall(original)} <= set(tokenize(combined))
            or (COMPARISON.search(original) and not any(COMPARISON.search(item) for item in queries))):
        raise ValueError("Decomposition lost an original entity, number or negation.")
    for item in queries:
        item_anchors = {anchor for anchor in anchors if _has_anchor(item, anchor)}
        if (UNRESOLVED_REFERENCE.search(item)
                or not (set(tokenize(item)) & original_terms)
                or (anchors and not item_anchors)
                or (COMPARISON.search(item) and len(anchors) >= 2 and len(item_anchors) < 2)):
            raise ValueError("A decomposed subquery lacks independent context.")
        if any(anchor not in anchors for anchor in _anchors(item)):
            raise ValueError("A decomposed subquery introduced an unsupported entity or number.")


def _local_expansion(query: str, maximum: int) -> tuple[str, tuple[str, ...]]:
    """Match whole dictionary terms or phrases anywhere in a sentence."""
    words = tokenize(query)
    present = set(words)
    additions = []
    matched = False
    for key, alternatives in EXPANSIONS.items():
        match = tokenize(key)
        if not any(words[i:i + len(match)] == match for i in range(len(words) - len(match) + 1)):
            continue
        matched = True
        for alternative in alternatives:
            novel = [term for term in tokenize(alternative) if term not in present and term not in additions]
            if novel and len(additions) + len(novel) <= maximum:
                additions.extend(novel)
    if not additions:
        return query, (("No local expansion terms matched this question." if not matched
                        else "No expansion terms were added within the configured term limit."),)
    return query + " " + " ".join(additions), ()


def validate_llm_output(text: str, strategy: str, original: str, maximum: int,
                        max_expansion_terms: int | None = None) -> tuple[str, ...]:
    """Require a JSON object with a query list and reject obvious intent loss."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as error:
        raise ValueError("Processing response was not valid JSON.") from error
    if not isinstance(data, dict) or set(data) != {"queries"} or not isinstance(data["queries"], list):
        raise ValueError("Processing response must contain only a queries array.")
    if len(data["queries"]) > (10 if strategy == "expansion" else maximum):
        raise ValueError("Processing response exceeded the query limit.")
    queries = _unique(data["queries"], 10 if strategy == "expansion" else maximum)
    if not queries:
        raise ValueError("Processing response contained no usable queries.")
    if strategy == "decomposition":
        _validate_decomposition(original, queries)
        return queries
    if strategy in ("rewriting", "multi_query") and any(not _safe(original, item) for item in queries):
        raise ValueError("Processing response lost an original constraint.")
    if strategy == "expansion" and any(not _safe(original, item) for item in queries):
        raise ValueError("Expansion lost an original constraint.")
    if strategy == "expansion" and any(not set(tokenize(original)) <= set(tokenize(item)) for item in queries):
        raise ValueError("Expansion must retain all original query terms.")
    if strategy == "expansion":
        original_terms = set(tokenize(original))
        additions = []
        for item in queries:
            novel = [term for term in tokenize(item) if term not in original_terms and term not in additions]
            if max_expansion_terms is not None and len(novel) > max_expansion_terms:
                raise ValueError("Expansion exceeded the term limit.")
            additions.extend(novel[:max(0, (max_expansion_terms or 0) - len(additions))]
                             if max_expansion_terms is not None else novel)
        if not additions:
            raise ValueError("Expansion returned no additional search terms.")
        return (original + " " + " ".join(additions),)
    return queries


def process_query(query: str, strategy: str = "original", method: str = "rule", *,
                  lowercase: bool = False, max_queries: int = 3, max_expansion_terms: int = 2,
                  model: str = DEFAULT_MODEL, llm=generate_response) -> ProcessedQuery:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a question to process.")
    if strategy not in STRATEGIES or method not in METHODS or type(max_queries) is not int or not 1 <= max_queries <= 10 or type(max_expansion_terms) is not int or not 0 <= max_expansion_terms <= 10:
        raise ValueError("Invalid query processing settings.")
    started = perf_counter()
    original = query.strip()
    base = normalize(original, lowercase=lowercase)
    queries = (original,)
    warning = None
    information = ()
    response = None
    requests = 0
    if strategy == "normalisation":
        queries = (base,)
    elif strategy == "rewriting" and method == "rule":
        queries = (re.sub(r"^(?:please\s+)?(?:tell me|can you tell me)\s+", "", base, flags=re.I).strip(" ?") or base,)
        if not _safe(original, queries[0]):
            queries = (original,)
    elif strategy == "expansion" and method == "rule":
        expanded, information = _local_expansion(base, max_expansion_terms)
        queries = (expanded,)
    elif strategy == "multi_query" and method == "rule":
        variants = [original]
        for term in tokenize(base):
            for extra in EXPANSIONS.get(term, ()):
                variants.append(base + " " + extra)
        queries = _unique(variants, max_queries)
    elif strategy in ("rewriting", "expansion", "decomposition", "multi_query"):
        if method != "llm":
            warning = "This strategy requires LLM processing; using the original query."
        else:
            instructions = ("Return only JSON of the form {\"queries\": [\"...\"]}. Create search queries, "
                            "not answers. Preserve intent, entities, identifiers, numbers, units, negation and "
                            "constraints. Do not add unsupported facts. ")
            instructions += {"rewriting": "Return one clearer search query.",
                             "expansion": (f"Return exactly one complete expanded search query in the queries array. "
                                           f"Include the original question verbatim and add at most {max_expansion_terms} "
                                           "closely relevant search terms. Do not return a list of synonyms or alternatives."),
                             "decomposition": (f"Split into at most {max_queries} standalone subquestions. "
                                               "Each must name its subject instead of using an unresolved pronoun. "
                                               "Together they must cover every entity, number, negation and requested part. "
                                               "A comparison subquestion must name both things being compared."),
                             "multi_query": f"Return at most {max_queries - 1} alternate phrasings of the same intent."}[strategy]
            try:
                requests = 1
                response = llm(original, model, temperature=0, top_p=1, top_k=None,
                               max_output_tokens=300, system_prompt=instructions,
                               response_format={"type": "json_object"})
                limit = max_queries - 1 if strategy == "multi_query" else (1 if strategy in ("rewriting", "expansion") else max_queries)
                transformed = validate_llm_output(response.answer, strategy, original, limit,
                                                  max_expansion_terms)
                queries = _unique((original, *transformed), max_queries) if strategy == "multi_query" else transformed
            except (InferenceError, ValueError) as error:
                if isinstance(error, InferenceError) and "No request was sent" in str(error):
                    requests = 0
                warning = f"Query processing fell back to the original query: {error}"
    return ProcessedQuery(original, strategy, tuple(queries), method,
                          perf_counter() - started, response.input_tokens if response else None,
                          response.output_tokens if response else None,
                          response.total_tokens if response else None, requests,
                          (warning,) if warning else (), bool(warning), information)


def retrieve_processed(processed: ProcessedQuery, *, mode="dense", dense_k=5, sparse_k=5,
                       k1=1.5, b=0.75, rrf_k=60, candidate_limit=None, final_k=5,
                       reranking=False, coverage=False, model_loader=None,
                       reranker_loader=None, retriever=retrieve_mode,
                       processing_reused=False) -> QuerySearch:
    started = perf_counter()
    options = dict(dense_k=dense_k, sparse_k=sparse_k, k1=k1, b=b, rrf_k=rrf_k,
                   candidate_limit=candidate_limit, model_loader=model_loader)
    per_query = tuple(retriever(query, mode, **options) for query in processed.generated_queries)
    provenance = {}
    if len(per_query) == 1:
        hits = per_query[0].hits
        provenance = {hit.record_id: (0,) for hit in hits}
    else:
        hits, raw = fuse_ranked_lists([row.hits for row in per_query], k=rrf_k)
        provenance = {key: tuple(value) for key, value in raw.items()}
    warnings = []
    limit = candidate_limit or max(dense_k, sparse_k) * len(per_query)
    if coverage and processed.strategy == "decomposition" and len(per_query) > 1:
        reserved = []
        for row in per_query:
            if row.hits and row.hits[0].record_id not in {hit.record_id for hit in reserved}:
                reserved.append(row.hits[0])
        if len(reserved) > limit:
            warnings.append("Candidate limit prevents one candidate per subquery.")
        selected = {hit.record_id for hit in reserved[:limit]}
        hits = reserved[:limit] + [hit for hit in hits if hit.record_id not in selected][:max(0, limit-len(selected))]
    else:
        hits = hits[:limit]
    if processed.strategy == "decomposition" and any(row.hits and not ({hit.record_id for hit in row.hits} & {hit.record_id for hit in hits}) for row in per_query):
        warnings.append("At least one subquery has no candidate after fusion and limits.")
    retrieval_seconds = perf_counter() - started
    skipped = max((row.skipped_versions for row in per_query), default=0)
    candidates = SearchResult(hits, retrieval_seconds, skipped, mode)
    ranking_options = {"model_loader": reranker_loader} if reranker_loader else {}
    ranking = rank_candidates(processed.original_query, hits, final_k, reranking, **ranking_options)
    final = SearchResult(ranking.hits, retrieval_seconds, skipped, mode)
    return QuerySearch(processed, per_query, candidates, final, provenance,
                       retrieval_seconds,
                       (0 if processing_reused else processed.latency_seconds) + perf_counter()-started,
                       tuple(warnings))
