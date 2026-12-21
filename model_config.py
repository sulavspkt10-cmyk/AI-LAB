"""Groq text chat models listed on the Free Plan. See the sources in README.md."""

DEFAULT_MODEL = "openai/gpt-oss-20b"

MODELS = {
    DEFAULT_MODEL: {
        "label": "GPT-OSS 20B",
        "max_completion_tokens": 65_536,
    },
    "openai/gpt-oss-120b": {
        "label": "GPT-OSS 120B",
        "max_completion_tokens": 65_536,
    },
    "qwen/qwen3.8-27b": {
        "label": "Qwen 3.8 27B (preview)",
        "max_completion_tokens": 16_384,
    },
}
