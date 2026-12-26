# AI Lab

AI Lab is a local Streamlit app for comparing language models through Groq. Give two models the same prompt and rate their answers side by side, or run a set of short questions with known answers. The app saves experiments in SQLite so you can revisit the prompts, answers, settings and timing later.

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

To verify manually, run `.\.venv\Scripts\python.exe -m streamlit run app.py`. Save a document on Document Intelligence, enter a question, select a strategy, preview it and search. Inspect the per-query results, provenance, warnings and timing. Click the separate answer button only if you want a cited answer. On RAG Benchmarking, select a dataset, strategies and retrieval mode, enable smoke mode, then run. Repeat with saved transformations to compare cached behavior. Run `.\.venv\Scripts\python.exe -m unittest discover -q` for the offline suite.
