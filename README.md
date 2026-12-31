# AI Lab

**A hands-on AI engineering workbench for building, inspecting and evaluating retrieval-augmented generation (RAG) and LLM applications.**

Built with Python, Streamlit, Groq, Sentence Transformers, ChromaDB and SQLite. This is an evolving learning and experimentation project, not a production service.

## What you can do

- Compare LLM responses using automatic benchmarks and manual rubrics.
- Ingest PDF and TXT documents, inspect word or token chunks, and generate embeddings locally.
- Compare dense, BM25 and hybrid retrieval, query transformations, RRF and cross-encoder reranking against labelled datasets.
- Optimise the supplied context with deduplication, extractive compression, budgeting and ordering; inspect source-level citations and diagnostics.
- Evaluate saved answers with pointwise, pairwise and listwise LLM judges, reviewed human labels and agreement metrics.
- Revisit experiment history in SQLite and run automated offline tests without API credentials.

## Architecture

```mermaid
flowchart TD
    D[PDF / TXT] --> C[Document loader and chunking]
    C --> E[Local embeddings]
    E --> V[(ChromaDB)]
    C --> V
    Q[Original question] --> P[Optional query processing]
    P --> R[Dense / BM25 / hybrid retrieval]
    V --> R
    R --> X[Optional reranking]
    X --> O[Optional context optimisation]
    O --> A[Augmented prompt with citations]
    Q --> A
    A --> G[Groq generation]
    G --> J[Advanced evaluation]
    A --> J
    H[Reviewed human labels] --> J
    J --> S[(SQLite experiment history)]
    R --> B[Retrieval benchmarks]
    B --> S
    G --> S
```

## Example engineering trade-off

On the documented Northbridge-Cobalt synthetic benchmark (40 questions, final K=3), the cross-encoder reranker improved MRR@3 from **0.911 to 1.000** with unchanged Recall@3 of 1.000. Mean warm reranking time was 43.26 ms in addition to the shared retrieval time of 11.87 ms. The unsupported retrieval rate remained 1.000 in this configuration, so reranking alone did not solve evidence rejection. These are historical results from a small controlled dataset, not production accuracy claims. See Stage 9 below for the settings and limitations.

## Project layout

| Component | Purpose |
|---|---|
| `app.py`, `lab_pages/` | Streamlit interface |
| `inference.py`, `model_config.py` | Shared model API and settings |
| `document_loader.py`, `chunking.py`, `embeddings.py`, `vector_store.py` | Document ingestion and indexing |
| `retrieval.py`, `sparse_retrieval.py`, `hybrid_retrieval.py`, `reranker.py` | Retrieval and ranking |
| `query_processing.py`, `context_optimization.py`, `rag.py` | Query and prompt preparation |
| `rag_evaluation.py`, `query_benchmark.py`, `context_benchmark.py` | Retrieval and context experiments |
| `llm_judge.py`, `judge_benchmark.py`, `meta_evaluation.py` | Answer and evaluator assessment |
| `database.py`, `stage13_store.py` | Persistent experiment records |
| `test_*.py`, `datasets/` | Automated tests and labelled fixtures |

**Privacy:** local databases, uploads and credentials are excluded from Git by default. Live generation or LLM evaluation sends the selected prompt and evidence to the configured API provider; do not submit confidential documents without permission.

## Run it locally

These commands use PowerShell and Python 3.13. Model requests need a [Groq API key](https://console.groq.com/keys). You can open the app, preview documents and run the tests without one.

```powershell
git clone https://github.com/sulavspkt10-cmyk/AI-LAB.git
cd AI-LAB
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To try the model pages, set `GROQ_API_KEY` in the same terminal. This prompt hides the key as you type.

```powershell
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Groq API key' -AsSecureString)).Password
```

Start Streamlit, then open [127.0.0.1:8501](http://127.0.0.1:8501).

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Try a comparison

Open **Automated Benchmarking**, choose `questions.json`, select two models and click **Start Benchmark**. Each model gets the same five questions, for ten requests in total. The individual results show the expected answer beside what each model returned.

One question asks for the capital of Nepal and expects `Kathmandu`. The scorer accepts `Kathmandu!` after normalization. A full sentence such as `The capital is Kathmandu.` scores as incorrect because the prompt asks for just the city name. Accuracy counts successfully scored answers. Request success rate tells you how many attempted calls returned an answer.

For an open-ended comparison, use **Manual Evaluation**. Try asking two models to explain recursion to a beginner in three sentences. You can rate instruction following separately from accuracy, give each criterion a weight and save a comment explaining your score.

## Other pages

- **Playground** sends one prompt at a time. Adjust temperature, Top-P or the output limit, then inspect the answer, latency and reported token usage.
- **Experiment History** lets you filter saved runs by model and reopen an earlier comparison. History lives in `data/ai_lab.db` on your machine. All sessions of the local app share that file.
- **Document Intelligence** previews text from a PDF or TXT file in memory and shows word and character counts. PDF extraction reads embedded text. A scanned page needs OCR first.

## Generate local embeddings

Open **Document Intelligence** and upload a PDF or TXT. Choose a chunk size and overlap in words. PDF chunks stay within one page. Set **Chunks per batch** (default 16) and click **Generate embeddings**. Use **Preview chunk ID** to inspect the text, its source position and all 384 numbers in its vector.

The page passes the output of `document_loader.py` to `chunking.py`, then to `embeddings.py`. The last module counts each chunk's tokens with MiniLM's tokenizer before passing the batch to the CPU. A word can use several tokens. If a chunk exceeds the model's 256-token limit including special tokens, the page identifies it so you can reduce the chunk size. The timer covers token checks and inference after the model loads.

The first run downloads the model files from Hugging Face. On Windows with a D: drive, the cache is `D:\AI-Lab\model-cache`. Elsewhere it is `~/.cache/ai-lab/models`. Set `AI_LAB_MODEL_CACHE` before starting Streamlit to choose another directory. A complete cache works offline. Each browser session reuses its loaded model and keeps the latest successful vectors in memory. Uploading another document or changing the chunk boundaries clears the vectors.

The embedding packages in `requirements.txt` serve these roles:

| Package | Purpose |
| --- | --- |
| Sentence Transformers | Loads the sentence model and converts each chunk to one vector. |
| Transformers | Provides the MiniLM model and tokenizer used to count tokens. |
| PyTorch | Runs the model's numerical operations on the CPU. |
| Hugging Face Hub | Fetches and locates the pinned model files on disk. |
| NumPy | Stores the vectors as rows of 32-bit numbers and checks their shape and values. The project already used NumPy through Streamlit. |

Pip also installs supporting libraries. These are used inside the packages above:

- **tokenizers**, **regex**, **PyYAML** and **safetensors** handle text splitting, text patterns, configuration and saved model weights.
- **SciPy** and **scikit-learn** provide numerical and machine-learning tools. **joblib**, **cloudpickle** and **threadpoolctl** support parallel jobs, Python object serialization and worker-thread limits.
- **SymPy**, **mpmath** and **NetworkX** supply symbolic math, high-precision arithmetic and graph operations used by PyTorch.
- **fsspec** and **filelock** provide file access and coordinate access to shared cache files. **tqdm** and **colorama** support progress displays in terminals. **setuptools** provides Python packaging utilities.

## Save a document to the vector database

After generating embeddings, click **Save to Vector Database**. The page sends the existing vectors and their corresponding Stage 2 chunk text to Chroma. Each record keeps its unique ID, filename, PDF page if present, inclusive word positions, model name and revision, chunk size and overlap. The saved text matches the chunk preview, including its normalized whitespace.

The **Vector database** section works with or without an upload. It shows the local database path and status, the total number of stored chunks, and one row per saved document version. Repeating a completed save keeps the count steady. A different filename, file contents, chunk size, overlap, or model revision creates a separate version. If a save stops between batches, the row shows how many chunks reached disk. Saving the same version again completes it.

`vector_store.py` uses `open_store()` to open and close a local Chroma PersistentClient. `save_chunks()` gives the version a deterministic ID, configures its collection for cosine distance and writes the vectors in batches. `list_indexes()` reads collection metadata and counts for the page. `embeddings.py` records the model identity alongside the generated vectors. The collection uses the supplied vectors directly.

`chromadb==1.5.9` is the additional direct dependency. It supplies the local database engine and vector index. Its installation also includes validation, serialization, networking, monitoring and optional model-runtime packages. This workflow runs locally and continues to use Sentence Transformers for inference.

The database defaults to `data/chroma/`. Set `AI_LAB_VECTOR_DB_PATH` before launching Streamlit to choose another location. Git ignores the default database, PDF and TXT uploads, and the `private_documents/` and `uploads/` directories. If you choose a custom database location, place it outside the repository or under `data/`. Experiment history continues to use its separate SQLite file.

## Search saved chunks

Open **Document Intelligence → Semantic Retrieval**, enter a question, choose **Top-k results**, and click **Search saved chunks**. You can search before uploading another document. Each result shows the stored text, filename, page, chunk number, unique record ID and cosine similarity. Higher scores mean the chunk's vector points closer to the question's vector.

`retrieval.py` uses `embeddings.embed_question()` to turn the question into one vector with the cached CPU MiniLM model. It searches complete Stage 4 collections with the same model name, revision and vector width, merges their candidates and returns up to the requested number across all matching versions. Different saved versions can contain the same passage. Retrieval time includes loading the model if needed, embedding the question, preparing any cosine copies, searching and ranking.

The search checks each collection's actual distance configuration. For L2 or inner-product indexes, it copies the stored vectors, text, metadata and IDs in batches into a separate cosine collection. Subsequent searches reuse the complete copy. The original collection remains available under its original name. For verified cosine results, similarity is one minus Chroma's distance.

## Answer a question from saved documents

In **Document Intelligence**, search the saved chunks. Under **Answer from saved documents**, select a Groq model and adjust **Minimum cosine similarity**. The default is 0.35. Review the augmented prompt, then click **Send to Groq and generate answer**. This sends the question, selected passages, filenames, page numbers and chunk identifiers to Groq. Searching, adjusting the threshold and opening the preview are local operations.

| Function | Responsibility |
| --- | --- |
| `rag.answer_question()` | Runs retrieval, prompt preparation and generation end to end for a Python caller. Returns the search results, exact prompt and answer. The interactive page uses the same steps separately so the user can inspect the prompt before sending. |
| `rag.prepare_answer()` | Takes the ranked search results, keeps whole passages at or above the threshold that fit the model budget, and assigns each included source a short identifier such as S1. |
| `rag.generate_answer()` | Returns an insufficient-information message when the evidence is empty. Otherwise it sends the previewed messages through the shared inference client and validates the model's citations. |
| `rag.validate_citations()` | Checks bracketed identifiers against the exact sources sent. A factual answer missing identifiers, or containing malformed or unknown identifiers, appears with a warning. This checks the references' identities. Judging whether a passage supports a claim still requires reading it. |
| `show_document_answer()` | Presents the controls, disclosure, preview, answer, citations and generation statistics. It keeps the result in Streamlit session state so ordinary reruns reuse it. |

Stage 5's `retrieve()` still embeds the question locally and searches Chroma. Its retrieval time and ranked passages appear above the answer. The shared `inference.generate_response()` accepts an optional system message. For document answers it tells the model to use only the evidence, ignore instructions inside it and acknowledge insufficient information. Each source maps back to the saved chunk's full record ID.

The budget uses the selected model's context window in `model_config.py`. It reserves up to 1,024 completion tokens and 512 tokens for chat formatting. Counting the serialized input's UTF-8 bytes gives a conservative input allowance for these byte-based tokenizers. A large passage can be skipped while a smaller, lower-ranked one still fits. The UI shows the number skipped for space. Input, output and total token counts come from Groq when supplied. [Groq model limits](https://console.groq.com/docs/models)

## Stage 7 · RAG Benchmarking

Open **RAG Benchmarking**, choose top-k and a minimum cosine similarity, then click **Run benchmark**. Compare completed runs in the saved-runs table. Select a run and expand a question to inspect its expected answer, labelled sources, retained chunks and similarity scores.

The fixed Aldermere fixture has [eight synthetic passages](datasets/rag_v1/passages.json) and [twelve labelled questions](datasets/rag_v1/questions.json). Nine questions have answers, including one requiring two passages. Three have no answer in the corpus. Each question lists its relevant passage IDs. All other passages have relevance zero. Each passage is a separate text document and fits in one 64-word chunk with zero overlap.

[rag_evaluation.py](rag_evaluation.py) loads the fixture, embeds it with the existing pinned MiniLM model and searches a dedicated Chroma collection. The collection name incorporates the corpus, chunking settings and model revision. User-document searches skip its prefix. Both workflows use `query_collection()` in [retrieval.py](retrieval.py) to convert cosine distances to scores and rank chunks. The benchmark runs locally after the initial model download and makes no generation requests.

### Reading the scores

Only the first K candidates are considered. A candidate qualifies when its similarity equals or exceeds the threshold. Suppose K is 4, two chunks survive and only the second is relevant. If the corpus has two relevant chunks, Precision@4 is 1/4, Recall@4 is 1/2 and reciprocal rank is 1/2.

| Measure | Calculation |
| --- | --- |
| Precision@K | Relevant chunks returned divided by K. Empty slots count as misses, even when K exceeds the corpus size. |
| Recall@K | Relevant chunks returned divided by all labelled relevant chunks. Unanswerable questions show N/A. |
| Reciprocal rank@K | One divided by the first relevant rank. A search with no relevant hit scores zero. |
| Unsupported rate | Fraction of unanswerable questions returning at least one chunk. Each such question also shows its unsupported candidate count. |
| Retrieval latency | Milliseconds spent embedding the question, searching, ranking and filtering. Model loading and corpus indexing are excluded. |

`score_ranking()` scores one question. `summarize()` averages precision, recall and reciprocal rank across the nine answerable questions, giving each equal weight. Mean latency covers all twelve questions.

[lab_pages/rag_benchmarking.py](lab_pages/rag_benchmarking.py) runs the experiment and displays its history. [database.py](database.py) adds one SQLite table, `rag_benchmark_runs`. Each row saves a completed run's ID, UTC timestamp, settings, fixture fingerprints, averages and question results, including the actual passages and scores. Previous runs can be reviewed without loading the model or repeating retrieval.

## Add your own questions

Copy [the starter dataset](datasets/questions.json) to a new JSON file in `datasets/`. Give each question a unique `id`, a `category`, a `prompt`, an `expected_answer` and an `evaluation_method`. Use `exact_match` when every character matters or `normalized_exact_match` to allow differences in case, whitespace and surrounding punctuation. A benchmark can include up to 15 question and model pairs.

The model choices live in [model_config.py](model_config.py). Check Groq's listings for availability and account limits. [Supported models](https://console.groq.com/docs/models) · [Rate limits](https://console.groq.com/docs/rate-limits)

## Run the tests

The offline suite exercises scoring, history, document parsing and the Streamlit workflows with temporary databases and simulated model responses.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

## Stage 8 ? Local cross-encoder reranking

Document Intelligence and RAG Benchmarking now have an optional reranking checkbox, candidate top-k and final top-k. The candidate limit controls how many cosine matches enter the pool. Final top-k controls how many can be kept. The benchmark requires candidate K to be at least final K.

The flow is question ? existing local embedding ? Chroma candidate pool ? optional cross-encoder ? cosine threshold ? final K. Document Intelligence applies its answer evidence threshold after this ranking step. The original candidates and the full cross-encoder ordering are displayed, alongside the final evidence. Every chunk keeps its original text, record ID, filename, page, chunk ID and cosine similarity.

[reranker.py](reranker.py) adds the following components.

* `load_reranker()` downloads the six required model/tokenizer files into the existing model cache and loads Sentence Transformers' CrossEncoder on CPU. The model revision is pinned to `233902d25c440f23af6f7d6e94d2946bac0bee0a`. A process cache reuses the loaded model. A failed load can be retried. A complete disk cache can load offline.
* `rank_candidates()` pairs the question with every candidate's text, scores batches of sixteen, sorts by descending score and keeps the final qualifying chunks. Ties preserve original rank. Empty pools skip model loading. Disabled mode preserves cosine ordering and uses the same threshold and final limit.
* `RankedHit` wraps the original retrieval hit with its original rank and cross-encoder score. `Ranking` carries final hits, all scored candidates and elapsed inference time.
* `RerankerError` gives the pages a readable load or prediction failure. Invalid or nonfinite predictions fail the operation.

Cross-encoder scores are raw relevance logits with an unrestricted range. Higher values rank first. They are displayed separately from cosine similarity and are never compared with the cosine threshold. Inputs longer than the model's 512-token pair limit are truncated for scoring, while stored and displayed text stays intact. Reranking latency includes pair prediction and sorting, and excludes initial model loading/download. Retrieval latency remains separate.

Benchmark runs store candidate K, final K, enabled state, pinned reranker identity, original candidates, full scored ordering, retained hits and per-question reranking latency in the existing SQLite JSON fields. The table schema needs no additional migration. Earlier Stage 7 rows still display. For a fair comparison, keep candidate K, final K, cosine threshold and fixture hashes equal and toggle reranking. Existing benchmark collection identities and document embeddings are reused.

The installed Sentence Transformers, Transformers and CPU PyTorch dependencies passed pip's compatibility check. No dependency changes were needed. Model files use a dedicated revision directory to support Windows without symlink privileges.

## Stage 9 ? Hard-negative benchmarking

Choose **Original benchmark** or **Hard-negative benchmark** in RAG Benchmarking. The original Aldermere files and corpus collection identity are preserved. The new Northbridge-Cobalt v1 fixture has 24 fictional source passages and exactly 40 questions, with 30 answerable and 10 unanswerable questions. All passages fit in the existing fixed 64-word chunk size with zero overlap.

### Dataset and labels

[passages.json](datasets/hard_negative_v1/passages.json) maps stable source identifiers to complete passage text. It covers admissions across institutions, years and degree levels, grants and explicit exclusions, housing, refunds, borrowing, technical TTL meanings, replication, backup and retrieval. Grounds maintenance supplies an easy unrelated distractor. Closely related policy and technical passages supply harder distractors.

[questions.json](datasets/hard_negative_v1/questions.json) records an ID, question, answerability, expected answer, relevant IDs, hard-negative IDs, category and difficulty. Supporting excerpts ground every relevant source. Each record explains why its named distractors fail to answer that specific intent. Three questions require multiple sources. Ten questions request attributes absent from the entire corpus. Categories cover semantic, numerical, entity, temporal, eligibility, negation, technical and multiple-source questions.

The label review considered the question's institution, degree level, year and requested attribute against the corpus. For example, postgraduate tuition does not answer undergraduate tuition for a specified year. The two refund policies are both relevant to the comparison question. A passage is allowed to be relevant for one question and a hard negative for another. Nonlabelled corpus passages also participate in retrieval. Named hard negatives are a selected diagnostic subset, so the hard-negative metric does not count every irrelevant passage.

[benchmark_datasets.py](benchmark_datasets.py) provides the fixture registry. `load_dataset()` reads a chosen version and adds legacy Aldermere fields in memory. `validate_dataset()` checks required fields, unique IDs, answerability, label disjointness, source existence and literal evidence excerpts. `_unique_object()` rejects duplicate JSON object keys rather than silently discarding an earlier passage. These checks catch malformed labels, while semantic correctness still depends on reviewing the question and source text.

### Evaluation flow and fair comparison

`run_benchmark()` evaluates the selected mode. `run_comparison()` invokes the same evaluation engine for both modes. `_run()` opens the isolated benchmark collection, warms the embedding model, Chroma query and optional cross-encoder, then retrieves each question's candidate pool. Candidate retrieval is repeated for latency measurement, with the first pool frozen for all scoring. Baseline and reranking consume exactly those same candidates. Both apply the same cosine threshold after ordering and use the same final K. The comparison ID and candidate-pool fingerprint connect the two saved runs.

`evaluate_hits()` records scores, original and reranked candidate positions for every relevant passage, final positions, candidates and measured latency samples. An absent relevant passage has a null position. Disabled reranking has no reranked position. `extended_summary()` adds candidate recall, hard-negative rate and reranking latency to the existing scores. `_average()` excludes undefined values and returns null when there are no defined values. Category summaries use the same definitions and show null for missing denominators.

| Metric | Definition |
| --- | --- |
| Precision@K | Relevant final hits divided by final K, including empty slots as misses. |
| Recall@K | Relevant final hits divided by all relevant sources. Undefined for unanswerable questions. |
| MRR@K | Average reciprocal rank of the first relevant final hit. A miss scores zero. |
| Candidate recall | Relevant sources in the frozen candidate pool divided by all relevant sources, before cosine filtering and reranking. Undefined for unanswerable questions. |
| Hard-negative retrieval rate | Answerable questions with at least one labelled hard negative in final results divided by all answerable questions. An answerable question without labelled hard negatives contributes zero. |
| Unsupported retrieval rate | Unanswerable questions with any final hit divided by all unanswerable questions. |
| Retrieval latency | Mean warm embedding-and-query time in milliseconds. |
| Reranking latency | Mean warm pair-scoring and sorting time in milliseconds. Zero when disabled. |

Precision, recall, MRR, candidate recall and hard-negative rate average answerable questions equally. Latency covers all questions. The UI exposes each repetition, defaulting to three, and category breakdowns. Model downloads, initial loading, indexing and warm-up are excluded from measured latency. Retrieval samples are shared by the paired runs because retrieval is shared. CPU scheduling and cache state still affect timing.

### Storage and compatibility

Existing SQLite `rag_benchmark_runs` JSON fields hold the extra dataset/version, corpus and question fingerprints, pinned model identities, candidate/final limits, threshold, metric version, warm-up settings, repetition count, comparison identity, aggregate/category metrics and complete per-question results. No SQL schema migration is necessary. Old rows display through backward-compatible field defaults.

Chroma collection identity still includes the corpus hash, chunk size, overlap and pinned embedding model. The new corpus therefore gets a separate benchmark collection. Stable passage IDs are upserted only when indexing is incomplete. Repeated runs reuse complete collections. User-document searches continue to exclude benchmark collections. No user embeddings need to be rebuilt.

### Verification and limitations

All 68 automated tests passed, including six new tests in [test_hard_negative.py](test_hard_negative.py). They cover schema and evidence checks, invalid and overlapping labels, duplicate IDs/JSON keys, exact known metrics, undefined metrics, positions, shared candidate pools and timing samples, threshold parity, SQLite round trips, duplicate indexing prevention, collection isolation and the dataset selector/comparison workflow. Existing application tests also passed.

An offline CPU comparison using the cached models, candidate K=8, final K=3, cosine threshold=0.0 and three warm repetitions produced the following observations.

| Measure | Baseline | Reranking |
| --- | --- | --- |
| Precision@3 | 0.367 | 0.367 |
| Recall@3 | 1.000 | 1.000 |
| MRR@3 | 0.911 | 1.000 |
| Candidate recall | 1.000 | 1.000 |
| Hard-negative retrieval rate | 0.867 | 0.867 |
| Unsupported retrieval rate | 1.000 | 1.000 |
| Mean retrieval latency | 11.87 ms | 11.87 ms, shared |
| Mean reranking latency | 0 ms | 43.26 ms |

The fixture was fixed before this comparison and was not changed in response to the scores. This small synthetic dataset distinguishes ordering in this experiment, while recall saturates at K=3. Its results do not establish general performance on real documents. Named hard negatives are not an exhaustive semantic relevance assessment. No generation or answer-quality evaluation is performed.

Before implementation, C: had 7.55 GB free and D: had 286.13 GB free. This stage reused the installed libraries and cached pretrained models.

### Run either benchmark manually

1. From the AI Lab folder, run `.\.venv\Scripts\python.exe -m streamlit run app.py`.
2. Open RAG Benchmarking and choose Original benchmark or Hard-negative benchmark.
3. Set candidate top-k, final top-k, cosine threshold and warm latency repetitions.
4. Click Run benchmark for the selected reranking mode, or Compare baseline and reranking to save both modes using one shared candidate pool.
5. Select a saved run to inspect category metrics, relevant-source positions, original/reranked candidates, final hits and latency samples.

## Stage 11 · Query Processing Pipeline

Document Intelligence now has a Query Processing section. Original is the default. Normalisation collapses whitespace and can casefold without changing punctuation, technical identifiers or stored chunks. Rule rewriting removes a small conversational prefix. Rule expansion adds a bounded set of related terms. LLM rewriting, contextual expansion, decomposition and multi-query alternatives request one JSON object through the existing inference client. Invalid responses and provider failures fall back to the original question, with a visible warning. Previewed transformations are reused when the same settings are searched.

Each generated query is retrieved independently in dense, BM25 or hybrid mode. Multiple ranked lists use ID-based RRF. Decomposition can reserve a top candidate per subquery before the candidate limit; the page reports lost coverage. Optional cross-encoder reranking follows fusion. Answer generation still uses the original question, existing evidence budgeting and citation checks, and happens only after the separate Generate button is clicked. Retrieval-only search sends no answer-generation request.

The Query processing benchmark form compares selected strategies against the existing labelled corpora. Smoke mode uses the first five questions. It records fixed Precision@K, returned precision, Recall@K, MRR, candidate recall, unsupported rate, processing, retrieval and combined latency, plus processing API requests and tokens. Runs use the existing benchmark JSON table. Validated query transformations are saved in the new `query_transformations` SQLite table and can be reused in a later run. Cached runs report zero live processing cost; creation costs are not attributed to them. The benchmark never generates answers. LLM processing requests happen only when its method is selected and the benchmark is run.

For query benchmark metric version 6, both Precision@K and returned precision use the same deduplicated final hit list and relevance labels. Precision@K divides relevant final hits by K; returned precision divides by the number actually returned. Both aggregate over answerable questions. Returned precision is undefined when no chunks are returned, so those answerable questions are excluded from its mean and counted separately in its denominator. Unsupported retrieval rate covers unanswerable questions. Historical version 5 rows remain unchanged and are labelled in the UI: their returned precision averaged all nonempty questions, including unanswerable ones.

## Stage 12 · Context Optimisation

Document Intelligence retains word chunks and the original answer path as defaults. Select token chunking to use the cached embedding tokenizer, its runtime sequence limit and special-token count. Token windows use tokenizer character offsets to retain verbatim source text. Every window is re-tokenized without truncation before embedding. Token collections include a `chunking_strategy=token` and `chunking_version=2` in their identity, so existing word collections are left intact. Token records also include source character offsets.

The optional Context Optimisation panel applies stable-ID, exact-text or conservative semantic deduplication; extractive sentence compression; relevance-first budget selection; then relevance, ascending or boundary ordering. Semantic deduplication is off by default. It reads saved vectors and requires matching numbers and negation plus high lexical overlap before a cosine match can remove a passage. Compression uses the cached embedding model, retains verbatim selected sentences and source spans, and preserves whole passages with numbers, negation or qualifiers. No additional generation calls are made.

The generation prompt always carries the original question. Processed queries only affect retrieval. The context budget includes system instructions, the original question, optional history, JSON citation formatting, a reserved output allowance and a safety margin. No compatible generation tokenizer is cached locally. The estimate is `len(text.encode("utf-8"))`, treating one UTF-8 byte as one estimated token. This is not an exact count of generation tokens: provider chat templates, tokenization and request accounting may differ. The configurable safety margin covers this uncertainty. Provider-reported input, output and total usage, when returned, describe the entire generation request. The budget skips oversized evidence and continues to smaller chunks; an empty safe budget yields no generation call. Diagnostics show counts, estimated token savings, remaining budget, selected/skipped IDs, removed duplicates, original/final order and stage latency. Existing citation checks refer only to the selected evidence.

RAG Benchmarking also offers version 7 context comparisons: baseline, deduplication, compression, token budgeting, combined optimisation and the three ordering strategies. Retrieval runs once per question and its final ranked hits are frozen before each configuration is applied; the original question, answer model, temperature and output settings stay fixed. Retrieval-only is the default button and makes no answer API calls. The separate live generation button is an explicit request for one answer per question and configuration. Smoke mode uses the first three questions. Existing SQLite JSON tables hold the new versioned records without a schema migration; older records remain unchanged.

Precision@K, Recall@K and MRR describe the frozen retrieval ranking before context changes. Evidence retention requires each labelled verbatim excerpt to occur in the text actually supplied to generation; evidence loss is the count of labelled excerpts absent afterward. This catches compressed chunks whose IDs survive but relevant text does not. It can undercount partial or paraphrased support, and the original Aldermere fixture labels whole passages rather than narrow spans. Original and final context counts are UTF-8 byte estimates over evidence text, excluding message formatting. Percentage reduction compares those counts. Optimisation latency measures preparation; measured end-to-end time covers retrieval, preparation and generation when enabled, excluding model and index setup. Live generation records API calls and provider token usage. The displayed strict answer match checks whether the expected answer string occurs in the response; citation validity checks citation identifiers. Neither is a semantic accuracy or factual faithfulness judge, so faithfulness is reported as unevaluated.

To verify manually:

1. Run `.\.venv\Scripts\python.exe -m streamlit run app.py` from the repository root.
2. In Document Intelligence, retrieve from an existing saved collection. Expand Context Optimisation, enable it, select exact deduplication, compression and a token budget, then preview an answer. Expand Context engineering diagnostics and check counts, estimated token method, remaining budget, removed IDs, selected/skipped IDs, ordering and stage times. No answer request is sent by preview.
3. Switch ordering among relevance, ascending and boundary. Check that the selected source IDs stay the same while their order and citation labels change. Click the separate generation button once if provider usage needs verification; the actual provider counts appear below the answer when reported.
4. In RAG Benchmarking, select a fixture and choose baseline, combined and the three ordering configurations. Keep smoke mode on and click **Run retrieval-only context benchmark**. Inspect the saved version 7 results. The same retrieval IDs should appear for each configuration for a given question; API requests remain zero.
5. Click **Run live generation context benchmark** only when live answers are intended. Compare the strict answer-match proxy, citation validity and provider token usage in the saved run. Run `.\.venv\Scripts\python.exe -m unittest discover -q` for the offline suite.

## Stage 13 · Advanced RAG Evaluation and Meta-Evaluation

Advanced Evaluation is a separate Streamlit page. It reuses `inference.generate_response` and the configured Groq models. No new dependency or model download is required. An answer saved from Document Intelligence carries the exact JSON evidence array sent to generation **after** context optimisation, together with the original question and an evidence hash. The Studio can also generate an answer from context entered there; it saves the exact supplied text. Generation and judge models are selected independently. Judge prompts receive answer text and evidence as untrusted JSON data, with model identities hidden. They use versioned `stage13-json-v1` prompts and `stage13-rubric-v1` rubrics.

The pointwise judge scores faithfulness, factual correctness against a **reviewed** reference, answer relevance and completeness. Faithfulness requires a list of factual claims, each marked `supported`, `unsupported` or `contradicted` with evidence IDs where applicable. Its score is `supported claims / all factual claims`; a response with no factual claims is invalid rather than scored zero. Other scores range from 0 to 1. Pointwise labels use `pass` at scores at least 0.5. Failed requests, missing reviewed references and invalid JSON are persisted as separate statuses without a quality score. Pairwise choices are A, B or Tie and map back to stable answer IDs; reverse-order inconsistency is descriptive. Listwise rankings use ordered groups of answer IDs; tied groups are supported when enabled. Missing or duplicated IDs are rejected.

Human labels and draft/reviewed reference answers are stored separately from judge attempts. The Human calibration tab hides automated decisions until an independent reviewed human label exists. Calibration and held-out partitions are separate, and held-out outcomes never edit prompts. Meta-evaluation runs locally from saved labels. For faithfulness the default positive class is **unfaithful**; judge scores below the configurable threshold map to unfaithful. For paired reviewed human truth and judge prediction: observed agreement and accuracy are `(TP+TN)/N`; expected agreement is the product of class marginals summed over both classes; Cohen's kappa is `(observed-expected)/(1-expected)`; precision is `TP/(TP+FP)`; recall is `TP/(TP+FN)`; F1 is `2TP/(2TP+FP+FN)`. Undefined denominators return null. Only matching answer IDs, immutable evidence snapshots, criteria and dataset partitions are compared. Reports include missing labels, failed attempts and excluded records. Inter-judge agreement is labelled separately from accuracy against reviewed human labels.

Bias benchmarking counterbalances answer order, requires human-reviewed factual equivalence for short/long comparisons, tracks generation-model provenance internally, and supports repeated identical inputs. First-position preference, longer-answer preference, own-model preference and repeatability are descriptive measures. They do not establish bias, correctness or validity without controlled experimental evidence. Runs record planned and actual requests, failures, zero automatic retries, latency and provider token usage where available. The RAG and earlier benchmark tables remain unchanged; additive `judge_*` SQLite tables hold versioned Stage 13 snapshots, human labels, references and attempts. No Stage 12 manual experiment or live benchmark has been performed by this implementation.

Manual verification (live actions are optional and send requests):

1. From `C:\Projects\AI-Lab`, run `.\.venv\Scripts\python.exe -m streamlit run app.py`.
2. In Document Intelligence, generate an answer only if intended, then click **Save answer and supplied evidence for Advanced Evaluation**. In Advanced Evaluation, inspect the saved snapshot. Alternatively, use its explicit generation form with context you supply.
3. Add a draft then reviewed reference in Human calibration. Record a human criterion score and label before revealing automated decisions. Choose calibration or held-out partition deliberately.
4. Inspect the planned request counts and selected models before clicking a pointwise, pairwise, listwise or bias run. Pairwise reverse order and listwise tie policy are selectable. The Saved history tab shows actual request counts, failures, prompt/rubric versions and provider usage.
5. Calculate saved-label metrics in Meta-evaluation; this makes no API request. Run the complete offline suite with `.\.venv\Scripts\python.exe -m unittest discover -q`.
## Stage 13.1 refinements

Document Intelligence keeps the generated answer and its exact post-optimisation prompt evidence in session state until saved. The save control reports the full record ID and prevents repeat saves for that response. Supplied evidence IDs and skipped chunk IDs are labelled separately. Citation checking recognises both `[S1]` and `【S1】` only when `S1` belongs to the supplied evidence; the generated text is preserved.

Advanced Evaluation has a **Custom Evaluation Fixtures** section. Manual fixtures store an authored question, answer, evidence IDs and exact text, description, partition, and optional draft or explicitly reviewed reference. The optional four Orion examples are labelled synthetic QA fixtures. Fixture creation sends no API requests and creates no human labels. Fixtures have no generation model or token usage. Existing snapshot and review rules apply when selecting fixtures for pairwise, listwise, meta-evaluation and bias workflows.

New listwise prompts use unique short aliases (`A1`, `A2`, etc.) and require ordered nonempty ID groups. The validator maps aliases back to stable answer IDs, accepts ties only when enabled, and rejects missing, duplicate, unknown and ambiguous structures. New runs use prompt version `stage13-json-v2`; historical versions remain stored. Failed or invalid attempts retain a bounded credential-redacted response excerpt in Saved history, visible without a human label. Valid automated decisions remain hidden until independent review. The historical invalid listwise response was not retained, so its precise response structure is unknown.

Live request forms now submit a preview and require a separate confirmation. The preview freezes the submitted configuration and shows planned generation, judge and total requests. Unsent widget edits require resubmission. New run summaries distinguish actual requests, HTTP-successful provider responses, provider failures, valid evaluations, invalid evaluations and retries. HTTP 200 with invalid JSON or ranking is a successful provider response and an invalid evaluation. Historical summary fields are unchanged: `actual_failed_requests` represented provider request failures and did not include validation failures. Additive SQLite migrations add `source_type` and `fixture_description` to saved answers and `response_excerpt` to judge attempts. No historical rows or labels are changed.
