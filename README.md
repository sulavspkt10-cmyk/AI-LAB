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

## Add your own questions

Copy [the starter dataset](datasets/questions.json) to a new JSON file in `datasets/`. Give each question a unique `id`, a `category`, a `prompt`, an `expected_answer` and an `evaluation_method`. Use `exact_match` when every character matters or `normalized_exact_match` to allow differences in case, whitespace and surrounding punctuation. A benchmark can include up to 15 question and model pairs.

The model choices live in [model_config.py](model_config.py). Check Groq's listings for availability and account limits. [Supported models](https://console.groq.com/docs/models) · [Rate limits](https://console.groq.com/docs/rate-limits)

## Run the tests

The offline suite exercises scoring, history, document parsing and the Streamlit workflows with temporary databases and simulated model responses.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
