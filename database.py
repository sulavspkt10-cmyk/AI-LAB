"""Local SQLite persistence for AI Lab. No authentication or network access."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

from evaluation import score_manual
from inference import InferenceResult


DEFAULT_DB_PATH = Path(__file__).parent / "data" / "ai_lab.db"


SCHEMA = """
CREATE TABLE IF NOT EXISTS query_transformations (
    cache_key TEXT PRIMARY KEY,
    original_query TEXT NOT NULL,
    queries_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judge_references (
    id TEXT PRIMARY KEY, question_id TEXT NOT NULL, question TEXT NOT NULL,
    answer TEXT NOT NULL, partition TEXT NOT NULL CHECK(partition IN ('calibration','heldout')),
    state TEXT NOT NULL CHECK(state IN ('draft','reviewed')),
    reviewer TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judge_answers (
    id TEXT PRIMARY KEY, question_id TEXT NOT NULL, question TEXT NOT NULL,
    answer TEXT NOT NULL, generation_model TEXT, generation_config_json TEXT NOT NULL,
    evidence_snapshot_json TEXT NOT NULL, evidence_hash TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'generated', fixture_description TEXT NOT NULL DEFAULT '',
    partition TEXT NOT NULL CHECK(partition IN ('unassigned','calibration','heldout')),
    reference_id TEXT REFERENCES judge_references(id),
    created_at TEXT NOT NULL, generation_latency REAL,
    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER
);
CREATE TABLE IF NOT EXISTS judge_runs (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS judge_generation_attempts (
    id TEXT PRIMARY KEY, question_id TEXT NOT NULL, generation_model TEXT NOT NULL,
    status TEXT NOT NULL, error TEXT, answer_id TEXT REFERENCES judge_answers(id),
    latency_seconds REAL, api_requests INTEGER NOT NULL, failed_requests INTEGER NOT NULL,
    retries INTEGER NOT NULL, input_tokens INTEGER, output_tokens INTEGER,
    total_tokens INTEGER, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judge_evaluations (
    id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES judge_runs(id),
    answer_ids_json TEXT NOT NULL, method TEXT NOT NULL, criterion TEXT NOT NULL,
    judge_model TEXT NOT NULL, presentation_order_json TEXT NOT NULL,
    partition TEXT NOT NULL, evidence_hash TEXT NOT NULL,
    reference_id TEXT REFERENCES judge_references(id),
    status TEXT NOT NULL, result_json TEXT, error TEXT, prompt TEXT NOT NULL,
    response_excerpt TEXT,
    prompt_version TEXT NOT NULL, rubric_version TEXT NOT NULL,
    http_status INTEGER,
    latency_seconds REAL NOT NULL, api_requests INTEGER NOT NULL,
    failed_requests INTEGER NOT NULL, retries INTEGER NOT NULL,
    input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS judge_human_labels (
    id TEXT PRIMARY KEY, answer_id TEXT NOT NULL REFERENCES judge_answers(id),
    criterion TEXT NOT NULL, evaluator TEXT NOT NULL,
    score REAL CHECK(score BETWEEN 0 AND 1),
    binary_label TEXT NOT NULL CHECK(binary_label IN ('pass','fail')),
    explanation TEXT NOT NULL, notes TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('draft','reviewed')),
    rubric_version TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE(answer_id, criterion, evaluator)
);
CREATE TABLE IF NOT EXISTS judge_equivalence_reviews (
    id TEXT PRIMARY KEY, short_answer_id TEXT NOT NULL REFERENCES judge_answers(id),
    long_answer_id TEXT NOT NULL REFERENCES judge_answers(id),
    reviewer TEXT NOT NULL, equivalent INTEGER NOT NULL CHECK(equivalent IN (0,1)),
    notes TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE(short_answer_id,long_answer_id,reviewer)
);
CREATE INDEX IF NOT EXISTS idx_judge_eval_run ON judge_evaluations(run_id);
CREATE INDEX IF NOT EXISTS idx_judge_eval_status ON judge_evaluations(status);
CREATE INDEX IF NOT EXISTS idx_judge_answer_partition ON judge_answers(partition, question_id);
CREATE TABLE IF NOT EXISTS rag_benchmark_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    results_json TEXT NOT NULL,
    comparison_id TEXT,
    retrieval_mode TEXT,
    reranking INTEGER,
    metric_version INTEGER,
    timing_version INTEGER
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    prompt TEXT NOT NULL,
    model TEXT NOT NULL,
    answer TEXT NOT NULL,
    temperature REAL NOT NULL CHECK (temperature BETWEEN 0 AND 2),
    top_p REAL NOT NULL CHECK (top_p BETWEEN 0 AND 1),
    max_output_tokens INTEGER NOT NULL CHECK (max_output_tokens > 0),
    http_status INTEGER NOT NULL,
    latency_seconds REAL CHECK (latency_seconds >= 0),
    input_tokens INTEGER CHECK (input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens >= 0),
    finish_reason TEXT,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS benchmarks (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    dataset TEXT NOT NULL,
    models_json TEXT NOT NULL,
    temperature REAL NOT NULL,
    top_p REAL NOT NULL,
    max_output_tokens INTEGER NOT NULL,
    summary_json TEXT NOT NULL,
    by_model_json TEXT NOT NULL,
    stop_reason TEXT
);
CREATE TABLE IF NOT EXISTS benchmark_results (
    id INTEGER PRIMARY KEY,
    benchmark_id TEXT NOT NULL REFERENCES benchmarks(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    model TEXT NOT NULL,
    question_id TEXT NOT NULL,
    category TEXT NOT NULL,
    prompt TEXT NOT NULL,
    expected_answer TEXT NOT NULL,
    evaluation_method TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed_request', 'not_attempted')),
    generated_answer TEXT,
    correct INTEGER CHECK (correct IN (0, 1) OR correct IS NULL),
    error TEXT,
    http_status INTEGER,
    latency_seconds REAL CHECK (latency_seconds >= 0),
    input_tokens INTEGER CHECK (input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens >= 0),
    UNIQUE (benchmark_id, ordinal)
);
CREATE TABLE IF NOT EXISTS manual_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    prompt TEXT NOT NULL,
    models_json TEXT NOT NULL,
    temperature REAL NOT NULL CHECK (temperature BETWEEN 0 AND 2),
    top_p REAL NOT NULL CHECK (top_p BETWEEN 0 AND 1),
    max_output_tokens INTEGER NOT NULL CHECK (max_output_tokens > 0)
);
CREATE TABLE IF NOT EXISTS manual_responses (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES manual_runs(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('success', 'failed_request', 'not_attempted')),
    answer TEXT,
    error TEXT,
    http_status INTEGER,
    latency_seconds REAL CHECK (latency_seconds >= 0),
    input_tokens INTEGER CHECK (input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens >= 0),
    total_tokens INTEGER CHECK (total_tokens >= 0),
    finish_reason TEXT,
    request_json TEXT,
    response_json TEXT,
    UNIQUE (run_id, model)
);
CREATE TABLE IF NOT EXISTS manual_evaluations (
    id INTEGER PRIMARY KEY,
    response_id INTEGER NOT NULL UNIQUE REFERENCES manual_responses(id) ON DELETE CASCADE,
    criteria_json TEXT NOT NULL,
    ratings_json TEXT NOT NULL,
    weights_json TEXT NOT NULL,
    contributions_json TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('unweighted', 'weighted')),
    percentage REAL NOT NULL CHECK (percentage BETWEEN 0 AND 100),
    comment TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_experiments_date ON experiments(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_experiments_model ON experiments(model, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_benchmarks_date ON benchmarks(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_benchmark_results_model ON benchmark_results(model, benchmark_id);
CREATE INDEX IF NOT EXISTS idx_manual_runs_date ON manual_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_manual_responses_model ON manual_responses(model, run_id);
"""


def database_path():
    """A path override is useful for isolated tests; normal runs use data/ai_lab.db."""
    return Path(os.environ.get("AI_LAB_DB_PATH", DEFAULT_DB_PATH))


def connect():
    """Open a connection with foreign keys enabled and schema created if needed."""
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    # Existing databases predate the comparison columns. Migrate in place.
    connection.execute("BEGIN IMMEDIATE")
    try:
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(rag_benchmark_runs)")}
        for name, kind in (("comparison_id", "TEXT"), ("retrieval_mode", "TEXT"),
                           ("reranking", "INTEGER"), ("metric_version", "INTEGER"),
                           ("timing_version", "INTEGER")):
            if name not in columns:
                connection.execute(f"ALTER TABLE rag_benchmark_runs ADD COLUMN {name} {kind}")
        judge_columns = {row["name"] for row in connection.execute("PRAGMA table_info(judge_runs)")}
        if "summary_json" not in judge_columns:
            connection.execute("ALTER TABLE judge_runs ADD COLUMN summary_json TEXT NOT NULL DEFAULT '{}'")
        evaluation_columns = {row["name"] for row in connection.execute("PRAGMA table_info(judge_evaluations)")}
        for name, kind in (("partition", "TEXT"), ("evidence_hash", "TEXT"),
                           ("reference_id", "TEXT"), ("http_status", "INTEGER"),
                           ("response_excerpt", "TEXT")):
            if name not in evaluation_columns:
                connection.execute(f"ALTER TABLE judge_evaluations ADD COLUMN {name} {kind}")
        reference_columns = {row["name"] for row in connection.execute("PRAGMA table_info(judge_references)")}
        if "reviewer" not in reference_columns:
            connection.execute("ALTER TABLE judge_references ADD COLUMN reviewer TEXT NOT NULL DEFAULT ''")
        answer_columns = {row["name"] for row in connection.execute("PRAGMA table_info(judge_answers)")}
        for name, kind in (("source_type", "TEXT NOT NULL DEFAULT 'generated'"),
                           ("fixture_description", "TEXT NOT NULL DEFAULT ''")):
            if name not in answer_columns:
                connection.execute(f"ALTER TABLE judge_answers ADD COLUMN {name} {kind}")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_rag_comparison "
                           "ON rag_benchmark_runs(comparison_id, retrieval_mode, reranking)")
        connection.commit()
    except Exception:
        connection.rollback()
        connection.close()
        raise
    return connection


def initialize_database():
    with connect() as connection:
        pass
    connection.close()


@contextmanager
def transaction():
    connection = connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@contextmanager
def reader():
    connection = connect()
    try:
        yield connection
    finally:
        connection.close()


def _clean(value):
    """Remove the active API key if a user pasted it into saved text."""
    if value is None:
        return None
    text = str(value)
    key = os.getenv("GROQ_API_KEY")
    return text.replace(key, "[REDACTED]") if key else text


def _json(value):
    return _clean(json.dumps(value, ensure_ascii=False))


def _decoded(value):
    return json.loads(value) if value is not None else None


def _inference_result(row):
    return InferenceResult(
        model=row["model"], request_payload=_decoded(row["request_json"]) or {},
        raw_response=_decoded(row["response_json"]) or {}, answer=row["answer"],
        status_code=row["http_status"], latency_seconds=row["latency_seconds"],
        input_tokens=row["input_tokens"], output_tokens=row["output_tokens"],
        total_tokens=row["total_tokens"], finish_reason=row["finish_reason"],
    )


def save_experiment(entry):
    """Insert once by UUID. A repeated Streamlit run cannot duplicate the row."""
    result = entry["result"]
    payload = result.request_payload
    with transaction() as connection:
        cursor = connection.execute("""
            INSERT INTO experiments (
                id, created_at, prompt, model, answer, temperature, top_p,
                max_output_tokens, http_status, latency_seconds, input_tokens,
                output_tokens, total_tokens, finish_reason, request_json, response_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
        """, (
            entry["id"], entry["timestamp"], _clean(payload["messages"][-1]["content"]),
            result.model, _clean(result.answer), payload["temperature"], payload["top_p"],
            payload["max_completion_tokens"], result.status_code, result.latency_seconds,
            result.input_tokens, result.output_tokens, result.total_tokens,
            _clean(result.finish_reason), _json(payload), _json(result.raw_response),
        ))
        return cursor.rowcount == 1


def get_experiments(model=None, query=None):
    sql = "SELECT * FROM experiments WHERE 1 = 1"
    args = []
    if model:
        sql += " AND model = ?"
        args.append(model)
    if query:
        sql += " AND (prompt LIKE ? OR answer LIKE ?)"
        args.extend([f"%{query}%", f"%{query}%"])
    sql += " ORDER BY created_at DESC, rowid DESC"
    with reader() as connection:
        rows = connection.execute(sql, args).fetchall()
    return [{"id": row["id"], "timestamp": row["created_at"],
             "result": _inference_result(row)} for row in rows]


def save_benchmark(entry):
    """Commit the run and all question rows together or roll them all back."""
    params = entry.get("parameters", {"temperature": 0.0, "top_p": 1.0,
                                      "max_output_tokens": 64})
    with transaction() as connection:
        cursor = connection.execute("""
            INSERT INTO benchmarks
            (id, created_at, dataset, models_json, temperature, top_p,
             max_output_tokens, summary_json, by_model_json, stop_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
        """, (entry["id"], entry["timestamp"], entry["dataset"],
               _json(entry["models"]), params["temperature"], params["top_p"],
               params["max_output_tokens"], _json(entry["summary"]),
               _json(entry["by_model"]), _clean(entry.get("stop_reason"))))
        if cursor.rowcount == 0:
            return False
        for ordinal, row in enumerate(entry["results"]):
            connection.execute("""
                INSERT INTO benchmark_results
                (benchmark_id, ordinal, model, question_id, category, prompt,
                 expected_answer, evaluation_method, status, generated_answer,
                 correct, error, http_status, latency_seconds, input_tokens,
                 output_tokens, total_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (entry["id"], ordinal, row["model"], row["question_id"],
                   row["category"], _clean(row["prompt"]), _clean(row["expected_answer"]),
                   row["evaluation_method"], row["status"],
                   _clean(row.get("generated_answer")),
                   int(row["correct"]) if row.get("correct") is not None else None,
                   _clean(row.get("error")), row.get("http_status"),
                   row.get("latency_seconds"), row.get("input_tokens"),
                   row.get("output_tokens"), row.get("total_tokens")))
        return True


def save_rag_benchmark(run):
    """Save all timing samples and scores as JSON, preserving older run formats."""
    save_rag_benchmarks([run])


def save_rag_benchmarks(runs):
    """Persist a comparison as one transaction so a partial group is never shown."""
    with transaction() as connection:
        for run in runs:
            config = run["config"]
            connection.execute("""
                INSERT INTO rag_benchmark_runs
                (id, created_at, config_json, summary_json, results_json,
                 comparison_id, retrieval_mode, reranking, metric_version, timing_version)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(id) DO NOTHING
            """, (run["id"], run["timestamp"], json.dumps(config),
                  json.dumps(run["summary"]), json.dumps(run["results"]),
                  config.get("comparison_id"), config.get("retrieval_mode", "dense"),
                  int(config.get("reranking", False)), config.get("metric_version"),
                  config.get("timing_version")))


def list_rag_benchmarks():
    with reader() as connection:
        rows = connection.execute("""
            SELECT id, created_at, config_json, summary_json FROM rag_benchmark_runs
            ORDER BY created_at DESC, rowid DESC
        """)
        return [dict(id=r["id"], timestamp=r["created_at"], config=json.loads(r["config_json"]),
                     summary=json.loads(r["summary_json"])) for r in rows]


def get_rag_benchmark_results(run_id):
    with reader() as connection:
        row = connection.execute("SELECT results_json FROM rag_benchmark_runs WHERE id = ?",
                                 (run_id,)).fetchone()
        return json.loads(row["results_json"]) if row else []


def save_query_transformations(transformations):
    """Store validated retrieval-only transforms, keyed by fixture and settings."""
    with transaction() as connection:
        for key, queries in transformations.items():
            if not isinstance(queries, (list, tuple)) or not queries or not all(isinstance(q, str) and q.strip() for q in queries):
                raise ValueError("Cannot save an empty or invalid query transformation.")
            connection.execute("""INSERT OR REPLACE INTO query_transformations
                (cache_key, original_query, queries_json) VALUES (?, ?, ?)""",
                (json.dumps(key), key[1], json.dumps(list(queries))))


def load_query_transformations():
    with reader() as connection:
        return {tuple(json.loads(row["cache_key"])): json.loads(row["queries_json"])
                for row in connection.execute("SELECT cache_key, queries_json FROM query_transformations")}


def get_benchmark_results(benchmark_id, model=None):
    """INNER JOIN only returns question rows belonging to an existing run."""
    sql = """SELECT r.* FROM benchmark_results AS r
             INNER JOIN benchmarks AS b ON b.id = r.benchmark_id
             WHERE b.id = ?"""
    args = [benchmark_id]
    if model:
        sql += " AND r.model = ?"
        args.append(model)
    sql += " ORDER BY r.ordinal"
    with reader() as connection:
        rows = connection.execute(sql, args).fetchall()
    return [{"model": row["model"], "question_id": row["question_id"],
             "category": row["category"], "prompt": row["prompt"],
             "expected_answer": row["expected_answer"],
             "evaluation_method": row["evaluation_method"], "status": row["status"],
             "generated_answer": row["generated_answer"],
             "correct": bool(row["correct"]) if row["correct"] is not None else None,
             "error": row["error"], "http_status": row["http_status"],
             "latency_seconds": row["latency_seconds"],
             "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
             "total_tokens": row["total_tokens"]} for row in rows]


def get_benchmarks(model=None, query=None):
    """LEFT JOIN retains even a valid empty benchmark run."""
    sql = """SELECT b.*, COUNT(r.id) AS result_count FROM benchmarks AS b
             LEFT JOIN benchmark_results AS r ON r.benchmark_id = b.id
             WHERE 1 = 1"""
    args = []
    if model:
        sql += " AND EXISTS (SELECT 1 FROM benchmark_results AS x WHERE x.benchmark_id = b.id AND x.model = ?)"
        args.append(model)
    if query:
        sql += " AND (b.dataset LIKE ? OR EXISTS (SELECT 1 FROM benchmark_results AS x WHERE x.benchmark_id = b.id AND x.prompt LIKE ?))"
        args.extend([f"%{query}%", f"%{query}%"])
    sql += " GROUP BY b.id ORDER BY b.created_at DESC, b.rowid DESC"
    with reader() as connection:
        rows = connection.execute(sql, args).fetchall()
    return [{"id": row["id"], "timestamp": row["created_at"],
             "dataset": row["dataset"], "models": _decoded(row["models_json"]),
             "parameters": {"temperature": row["temperature"], "top_p": row["top_p"],
                            "max_output_tokens": row["max_output_tokens"]},
             "summary": _decoded(row["summary_json"]),
             "by_model": _decoded(row["by_model_json"]),
             "stop_reason": row["stop_reason"],
             "results": get_benchmark_results(row["id"])} for row in rows]


def save_manual_run(entry):
    """Save the shared prompt and both outcomes in one transaction."""
    params = entry["parameters"]
    with transaction() as connection:
        cursor = connection.execute("""
            INSERT INTO manual_runs
            (id, created_at, prompt, models_json, temperature, top_p, max_output_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO NOTHING
        """, (entry["id"], entry["timestamp"], _clean(entry["prompt"]),
               _json(entry["models"]), params["temperature"], params["top_p"],
               params["max_output_tokens"]))
        if cursor.rowcount == 0:
            return False
        for model in entry["models"]:
            outcome = entry["outcomes"][model]
            result = outcome["result"]
            connection.execute("""
                INSERT INTO manual_responses
                (run_id, model, status, answer, error, http_status,
                 latency_seconds, input_tokens, output_tokens, total_tokens,
                 finish_reason, request_json, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (entry["id"], model, outcome["status"],
                   _clean(result.answer) if result else None,
                   _clean(outcome["error"]), outcome["http_status"],
                   result.latency_seconds if result else outcome.get("latency_seconds"),
                   result.input_tokens if result else None,
                   result.output_tokens if result else None,
                   result.total_tokens if result else None,
                   _clean(result.finish_reason) if result else None,
                   _json(result.request_payload) if result else None,
                   _json(result.raw_response) if result else None))
        return True


def save_manual_evaluation(run_id, model, evaluation):
    """Create or update a human rating for a successful saved response."""
    criteria = evaluation["criteria"]
    ratings = evaluation["ratings"]
    mode = evaluation["score"]["mode"]
    score = score_manual(ratings, criteria,
                         evaluation["score"]["weights"] if mode == "weighted" else None)
    with transaction() as connection:
        row = connection.execute("""
            SELECT r.id FROM manual_responses AS r
            INNER JOIN manual_runs AS m ON m.id = r.run_id
            WHERE m.id = ? AND r.model = ? AND r.status = 'success'
        """, (run_id, model)).fetchone()
        if row is None:
            raise ValueError("Only a successful saved response can be evaluated.")
        connection.execute("""
            INSERT INTO manual_evaluations
            (response_id, criteria_json, ratings_json, weights_json,
             contributions_json, mode, percentage, comment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(response_id) DO UPDATE SET
                criteria_json = excluded.criteria_json,
                ratings_json = excluded.ratings_json,
                weights_json = excluded.weights_json,
                contributions_json = excluded.contributions_json,
                mode = excluded.mode,
                percentage = excluded.percentage,
                comment = excluded.comment,
                updated_at = CURRENT_TIMESTAMP
        """, (row["id"], _json(criteria), _json(ratings), _json(score["weights"]),
               _json(score["contributions"]), score["mode"], score["percentage"],
               _clean(evaluation.get("comment", ""))))
    return score


def get_manual_runs(model=None, query=None):
    sql = "SELECT * FROM manual_runs AS m WHERE 1 = 1"
    args = []
    if model:
        sql += " AND EXISTS (SELECT 1 FROM manual_responses AS x WHERE x.run_id = m.id AND x.model = ?)"
        args.append(model)
    if query:
        sql += " AND m.prompt LIKE ?"
        args.append(f"%{query}%")
    sql += " ORDER BY m.created_at DESC, m.rowid DESC"
    with reader() as connection:
        runs = connection.execute(sql, args).fetchall()
        output = []
        for run in runs:
            rows = connection.execute("""
                SELECT r.*, e.criteria_json, e.ratings_json, e.weights_json,
                       e.contributions_json, e.mode, e.percentage, e.comment
                FROM manual_responses AS r
                LEFT JOIN manual_evaluations AS e ON e.response_id = r.id
                WHERE r.run_id = ?
            """, (run["id"],)).fetchall()
            outcomes, evaluations = {}, {}
            for row in rows:
                result = _inference_result(row) if row["status"] == "success" else None
                outcomes[row["model"]] = {"status": row["status"], "result": result,
                                           "error": row["error"],
                                           "http_status": row["http_status"],
                                           "latency_seconds": row["latency_seconds"]}
                if row["mode"] is not None:
                    evaluations[row["model"]] = {
                        "criteria": _decoded(row["criteria_json"]),
                        "ratings": _decoded(row["ratings_json"]),
                        "comment": row["comment"],
                        "score": {"mode": row["mode"], "percentage": row["percentage"],
                                  "weights": _decoded(row["weights_json"]),
                                  "contributions": _decoded(row["contributions_json"])},
                    }
            output.append({"id": run["id"], "timestamp": run["created_at"],
                           "prompt": run["prompt"], "models": _decoded(run["models_json"]),
                           "parameters": {"temperature": run["temperature"],
                                          "top_p": run["top_p"],
                                          "max_output_tokens": run["max_output_tokens"]},
                           "outcomes": outcomes, "evaluations": evaluations})
    return output


def filter_history(kind, *, model=None, query=None):
    readers = {"experiments": get_experiments, "benchmarks": get_benchmarks,
               "manual": get_manual_runs}
    if kind not in readers:
        raise ValueError("Unknown history type.")
    return readers[kind](model=model, query=query)


def delete_record(kind, record_id):
    """Delete one confirmed parent record; dependent rows cascade."""
    tables = {"experiments": "experiments", "benchmarks": "benchmarks",
              "manual": "manual_runs"}
    if kind not in tables:
        raise ValueError("Unknown history type.")
    with transaction() as connection:
        cursor = connection.execute(f"DELETE FROM {tables[kind]} WHERE id = ?", (record_id,))
        return cursor.rowcount == 1


def delete_all(kind):
    """Delete one record category after the UI's explicit confirmation."""
    tables = {"experiments": "experiments", "benchmarks": "benchmarks",
              "manual": "manual_runs"}
    if kind not in tables:
        raise ValueError("Unknown history type.")
    with transaction() as connection:
        return connection.execute(f"DELETE FROM {tables[kind]}").rowcount
