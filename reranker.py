"""CPU cross-encoder ranking, preserving the original retrieval records."""
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from embeddings import model_cache_dir

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
MODEL_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class RerankerError(Exception):
    """The local cross-encoder could not load or score candidates."""


@lru_cache(maxsize=1)
def load_reranker():
    """Download the pinned CPU weights once and cache the loaded model in memory."""
    try:
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder
        folder = model_cache_dir() / "cross-encoder-ms-marco-MiniLM-L6-v2" / MODEL_REVISION
        files = ["config.json", "model.safetensors", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"]
        snapshot = str(folder)
        if not all((folder / name).is_file() for name in files):
            snapshot = snapshot_download(
                repo_id=MODEL_NAME, revision=MODEL_REVISION, local_dir=str(folder),
                allow_patterns=files, max_workers=1)
        return CrossEncoder(snapshot, device="cpu", local_files_only=True, max_length=512)
    except Exception as error:
        raise RerankerError(f"Could not load {MODEL_NAME}: {error}") from error


@dataclass(frozen=True)
class RankedHit:
    hit: object
    original_rank: int
    score: float


@dataclass(frozen=True)
class Ranking:
    hits: list
    scores: list[RankedHit]
    elapsed_seconds: float


def rank_candidates(question, candidates, final_k, enabled=False, threshold=-1.0, *,
                    model_loader=load_reranker):
    """Score the whole pool, then apply the cosine threshold and final cut."""
    if type(final_k) is not int or final_k < 1 or not -1 <= threshold <= 1:
        raise ValueError("Choose a positive final K and cosine threshold from -1 to 1.")
    candidates = list(candidates)
    if not candidates:
        return Ranking([], [], 0.0)
    ranked = []
    elapsed = 0.0
    if enabled:
        try:
            model = model_loader()
            started = perf_counter()
            import torch
            with torch.inference_mode():
                values = np.asarray(model.predict(
                    [(question, hit.text) for hit in candidates], batch_size=16,
                    show_progress_bar=False, convert_to_numpy=True,
                    activation_fn=torch.nn.Identity())).reshape(-1)
            if len(values) != len(candidates) or not np.isfinite(values).all():
                raise ValueError("Expected one finite score per candidate.")
            ranked = [RankedHit(hit, i, float(score))
                      for i, (hit, score) in enumerate(zip(candidates, values), 1)]
            ranked.sort(key=lambda row: (-row.score, row.original_rank))
            elapsed = perf_counter() - started
        except RerankerError:
            raise
        except Exception as error:
            raise RerankerError(f"Cross-encoder scoring failed: {error}") from error
    ordered = [row.hit for row in ranked] if enabled else candidates
    return Ranking([hit for hit in ordered if hit.similarity >= threshold][:final_k], ranked, elapsed)
