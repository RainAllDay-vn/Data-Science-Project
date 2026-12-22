"""Rank functions by how likely they are to need changing for a pull request.

Uses our fine-tuned CodeRankEmbed (or the pre-trained one, see MODEL_NAME),
loaded and used exactly like step 6 does (src/process/step6_repo_negative_mining.py):
same model class, same query prefix, same normalized embeddings and dot-product score.
"""

import contextlib
import io
import logging
import os
import threading

import numpy as np

from . import parser  # noqa: F401  (puts src/process on sys.path)

log = logging.getLogger(__name__)

# Our fine-tuned CodeRankEmbed. Set RANKER_MODEL=cornstack/CodeRankEmbed (e.g. in .env)
# to compare with the pre-trained model. Both use the same prefix and scoring.
MODEL_NAME = os.getenv("RANKER_MODEL", "donggcao18/swerankembed-small-neg8")
# Same prefix as step 6; the model card says queries must start with it.
QUERY_PREFIX = "Represent this query for searching relevant code: "

_retriever = None
_lock = threading.Lock()  # one model, one GPU: encode one request at a time


class RankerUnavailable(RuntimeError):
    pass


def _download(model_name: str) -> str:
    """Download the model files and return the local folder.

    Loading from a folder is needed for models saved as model.safetensors only
    (like our fine-tuned one): when loading straight from the Hub, CodeRankEmbed's
    own loading code only looks for pytorch_model.bin and says the model was not found.
    Training-only files (optimizer state etc.) are skipped.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model_name,
        ignore_patterns=["*.pt", "training_args.bin", "trainer_state.json", "rng_state*", "README.md"],
    )


def _get_retriever():
    """Load the model once, on first use (the first load downloads ~0.5 GB)."""
    global _retriever
    if _retriever is None:
        try:
            from step6_repo_negative_mining import CachedRetrieverInference
        except ImportError as exc:
            raise RankerUnavailable(
                f"The ranking model's packages are not installed ({exc}). "
                "Run: pip install -r requirements.txt"
            ) from exc
        # Step 6 prints emoji while loading, which crashes on Windows consoles that are
        # not UTF-8. Capture its messages and log them instead.
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            _retriever = CachedRetrieverInference(model_name=_download(MODEL_NAME))
        for line in captured.getvalue().splitlines():
            log.info(line.encode("ascii", "replace").decode())
    return _retriever


def _encode(texts: list[str]) -> np.ndarray:
    with _lock:
        retriever = _get_retriever()
        embs = retriever._encode_texts(texts)  # normalized, like step 6
        return embs.float().cpu().numpy()


def embed_functions(
    model_texts: list[str],
    on_progress: "Optional[callable]" = None,  # noqa: F821 — typing kept loose
) -> np.ndarray:
    """One embedding per function. Uses `model_text`, the exact text step 5 builds.

    The optional ``on_progress`` callback receives ``(stage, status, message)``
    — ``"running"`` before encoding and ``"done"`` after — so the SSE stream can
    show progress for big repositories.
    """
    if not model_texts:
        return np.zeros((0, 0), dtype=np.float32)
    if on_progress is not None:
        on_progress("embed_functions", "running", f"Encoding {len(model_texts)} functions", None, None)
    out = _encode(model_texts)
    if on_progress is not None:
        on_progress("embed_functions", "done", f"Encoded {len(model_texts)} functions", None, None)
    return out


def embed_query(title: str, body: str) -> np.ndarray:
    """The training query is the issue text; the PR's title and description are the closest match."""
    text = f"{title}\n{body}".strip()
    return _encode([QUERY_PREFIX + text])[0]


def top_k(query_emb: np.ndarray, func_embs: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return (function index, score) for the k best functions, best first.

    Score is the dot product of normalized embeddings (cosine similarity), as in step 6.
    """
    if len(func_embs) == 0:
        return []
    scores = func_embs @ query_emb
    order = np.argsort(-scores, kind="stable")[:k]
    return [(int(i), float(scores[i])) for i in order]


# ---------------------------------------------------------------------------
# Explainability helpers (P1 #4)
# ---------------------------------------------------------------------------

# Names known to be fine-tunes of the base CodeRankEmbed model. When the
# configured MODEL_NAME is one of these, is_finetune_of is reported so the UI
# can clearly distinguish the base model from the project's fine-tunes.
_KNOWN_FINETUNES_OF_BASERANK = {
    "donggcao18/swerankembed-small-neg8",
    "donggcao18/swerankembed-small-neg8-128k",
    "nomic-ai/CodeRankEmbed-self-align",
}


def _coerce_str(value: object, default: str = "") -> str:
    return value if isinstance(value, str) else default


def build_query_info(title: object, body: object) -> dict:
    """Return the exact query text used for retrieval plus its character counts."""
    title_s = _coerce_str(title)
    body_s = _coerce_str(body)
    text = f"{title_s}\n{body_s}".strip()
    full = QUERY_PREFIX + text
    return {
        "prefix": QUERY_PREFIX,
        "title": title_s,
        "body": body_s,
        "text": full,
        "title_chars": len(title_s),
        "body_chars": len(body_s),
        "total_chars": len(full),
    }


def is_model_loaded() -> bool:
    """True if the heavy retriever has been loaded at least once."""
    return _retriever is not None


def get_model_info() -> dict:
    """Lightweight model metadata safe to read before the model is downloaded.

    `device` and `dtype` are reported only when the model is loaded; otherwise
    they are None to avoid forcing the heavy import.
    """
    name = MODEL_NAME
    repo_url = f"https://huggingface.co/{name}" if "/" in name else None
    is_finetune_of: str | None
    if name in _KNOWN_FINETUNES_OF_BASERANK:
        is_finetune_of = "nomic-ai/CodeRankEmbed"
    elif name == "nomic-ai/CodeRankEmbed":
        is_finetune_of = None
    else:
        # Any other custom model is treated as a fine-tune of the base model
        is_finetune_of = "nomic-ai/CodeRankEmbed"

    device: str | None = None
    dtype: str | None = None
    if _retriever is not None:
        try:
            underlying = getattr(_retriever, "model", _retriever)
            param = next(underlying.parameters(), None) if hasattr(underlying, "parameters") else None
            if param is not None:
                device = str(param.device)
                dtype = str(param.dtype).replace("torch.", "")
        except Exception:  # pragma: no cover — best effort only
            device, dtype = None, None

    return {
        "name": name,
        "is_finetune_of": is_finetune_of,
        "repo_url": repo_url,
        "device": device,
        "dtype": dtype,
        "query_prefix": QUERY_PREFIX,
    }


def compute_score_distribution(
    scores: np.ndarray, top_k: int = 10, bins: int = 12
) -> dict | None:
    """Aggregate stats + a histogram of similarity scores for the UI.

    Returns None for an empty input. Single-element and all-equal score arrays
    are handled without producing NaN or division-by-zero warnings.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.size == 0:
        return None

    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return None

    s_min = float(finite.min())
    s_max = float(finite.max())
    s_mean = float(finite.mean())
    s_std = float(finite.std()) if finite.size > 1 else 0.0  # ddof=0; 0 for single value
    s_median = float(np.median(finite))
    s_p25 = float(np.percentile(finite, 25))
    s_p75 = float(np.percentile(finite, 75))
    s_p95 = float(np.percentile(finite, 95))

    sorted_desc = np.sort(finite)[::-1]
    if sorted_desc.size >= 2 and sorted_desc[0] != sorted_desc[1]:
        top1_minus_top2_gap: float | None = float(sorted_desc[0] - sorted_desc[1])
    else:
        top1_minus_top2_gap = None

    # Histogram: split [s_min, s_max] into `bins` buckets. When all scores are
    # equal, collapse to a single bucket pinned at that value — np.histogram
    # silently expands ``range=(x, x)`` to ``[0, 1]`` instead of raising.
    if bins < 1:
        bins = 1
    bin_count = min(bins, max(1, int(finite.size)))
    if s_min == s_max:
        edges = np.array([s_min, s_max], dtype=float)
        hist = np.array([int(finite.size)])
    else:
        hist, edges = np.histogram(finite, bins=bin_count, range=(s_min, s_max))

    # Top-k scores drive which buckets are highlighted.
    k_eff = max(1, min(int(top_k), int(finite.size)))
    top_k_set = sorted_desc[:k_eff]

    histogram: list[dict] = []
    for i, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        count = int(hist[i])
        # A bucket "contains" a top-k score when its [start, end] range overlaps
        # any of the top-k values (inclusive of left, exclusive of right except
        # for the very last bucket which also includes its right edge).
        contains = False
        if count > 0:
            if i == len(edges) - 2:
                contains = bool(np.any((top_k_set >= start) & (top_k_set <= end)))
            else:
                contains = bool(np.any((top_k_set >= start) & (top_k_set < end)))
        histogram.append(
            {
                "start": float(start),
                "end": float(end),
                "count": count,
                "contains_top_k": contains,
            }
        )

    return {
        "count": int(finite.size),
        "min": s_min,
        "max": s_max,
        "mean": s_mean,
        "std": s_std,
        "median": s_median,
        "p25": s_p25,
        "p75": s_p75,
        "p95": s_p95,
        "top1_minus_top2_gap": top1_minus_top2_gap,
        "histogram": histogram,
    }
