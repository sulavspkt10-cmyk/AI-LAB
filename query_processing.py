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
              "latency": ("delay",), "backup": ("snapshot",)}
ANCHOR = re.compile(r"\b(?:\d+(?:\.\d+)*(?:[a-zA-Z]+)?|[A-Z][A-Z0-9_]{2,}|\d{1,3}(?:\.\d{1,3}){3})\b|C\+\+|C#")
ENTITY = re.compile(r"\b[A-Z][a-z]{2,}\b")
NEGATION = re.compile(r"\b(?:not|no|never|without|except|exclude|excluding)\b", re.I)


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


def validate_llm_output(text: str, strategy: str, original: str, maximum: int,
                        max_expansion_terms: int | None = None) -> tuple[str, ...]:
    """Require a JSON object with a query list and reject obvious intent loss."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError) as error:
        raise ValueError("Processing response was not valid JSON.") from error
    if not isinstance(data, dict) or set(data) != {"queries"} or not isinstance(data["queries"], list):
        raise ValueError("Processing response must contain only a queries array.")
    if len(data["queries"]) > maximum:
        raise ValueError("Processing response exceeded the query limit.")
    queries = _unique(data["queries"], maximum)
    if not queries or any(not _safe(original, item) for item in queries):
        raise ValueError("Processing response was empty or lost an original constraint.")
    if strategy == "expansion" and any(not set(tokenize(original)) <= set(tokenize(item)) for item in queries):
        raise ValueError("Expansion must retain all original query terms.")
    if strategy == "expansion" and max_expansion_terms is not None and any(
            len(set(tokenize(item)) - set(tokenize(original))) > max_expansion_terms for item in queries):
        raise ValueError("Expansion exceeded the term limit.")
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
    response = None
    requests = 0
    if strategy == "normalisation":
        queries = (base,)
    elif strategy == "rewriting" and method == "rule":
        queries = (re.sub(r"^(?:please\s+)?(?:tell me|can you tell me)\s+", "", base, flags=re.I).strip(" ?") or base,)
        if not _safe(original, queries[0]):
            queries = (original,)
    elif strategy == "expansion" and method == "rule":
        additions = []
        for term in tokenize(base):
            for extra in EXPANSIONS.get(term, ()):
                if extra not in tokenize(base) and extra not in additions:
                    additions.append(extra)
        selected_terms = additions[:max_expansion_terms]
        queries = (base + (" " + " ".join(selected_terms) if selected_terms else ""),)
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
                             "expansion": f"Add at most {max_expansion_terms} closely relevant terms while retaining every original term.",
                             "decomposition": f"Split into at most {max_queries} standalone subquestions with their relevant context.",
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
                          (warning,) if warning else (), bool(warning))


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
