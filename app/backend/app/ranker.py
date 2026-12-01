"""Rank functions by how likely they are to need changing for a pull request.

Placeholder until our own model is trained: the pre-trained CodeRankEmbed model,
loaded and used exactly like step 6 does (src/process/step6_repo_negative_mining.py):
same model class, same query prefix, same normalized embeddings and dot-product score.
"""

import contextlib
import io
import logging
import threading

import numpy as np

from . import parser  # noqa: F401  (puts src/process on sys.path)

log = logging.getLogger(__name__)

MODEL_NAME = "cornstack/CodeRankEmbed"
# Same prefix as step 6; the model card says queries must start with it.
QUERY_PREFIX = "Represent this query for searching relevant code: "

_retriever = None
_lock = threading.Lock()  # one model, one GPU: encode one request at a time


class RankerUnavailable(RuntimeError):
    pass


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
            _retriever = CachedRetrieverInference(model_name=MODEL_NAME)
        for line in captured.getvalue().splitlines():
            log.info(line.encode("ascii", "replace").decode())
    return _retriever


def _encode(texts: list[str]) -> np.ndarray:
    with _lock:
        retriever = _get_retriever()
        embs = retriever._encode_texts(texts)  # normalized, like step 6
        return embs.float().cpu().numpy()


def embed_functions(model_texts: list[str]) -> np.ndarray:
    """One embedding per function. Uses `model_text`, the exact text step 5 builds."""
    if not model_texts:
        return np.zeros((0, 0), dtype=np.float32)
    return _encode(model_texts)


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
