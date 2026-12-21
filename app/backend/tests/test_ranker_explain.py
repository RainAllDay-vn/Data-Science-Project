"""Tests for the new explainability helpers in app.ranker (P1 #4)."""

import numpy as np
import pytest

from app import ranker


# ---------- build_query_info ----------

def test_build_query_info_basic():
    info = ranker.build_query_info("Hello", "World")
    assert info["prefix"] == ranker.QUERY_PREFIX
    assert info["title"] == "Hello"
    assert info["body"] == "World"
    assert info["title_chars"] == len("Hello")
    assert info["body_chars"] == len("World")
    assert info["total_chars"] == len(info["text"])
    assert info["text"] == ranker.QUERY_PREFIX + "Hello\nWorld"


def test_build_query_info_empty_body():
    info = ranker.build_query_info("Title only", "")
    assert info["body"] == ""
    assert info["body_chars"] == 0
    assert info["text"] == ranker.QUERY_PREFIX + "Title only"


def test_build_query_info_handles_non_string_inputs():
    # inputs can be None when GitHub returns null bodies
    info = ranker.build_query_info(None, None)  # type: ignore[arg-type]
    assert info["title"] == ""
    assert info["body"] == ""


# ---------- get_model_info ----------

def test_get_model_info_default_model(monkeypatch):
    monkeypatch.setattr(ranker, "MODEL_NAME", "nomic-ai/CodeRankEmbed")
    info = ranker.get_model_info()
    assert info["name"] == "nomic-ai/CodeRankEmbed"
    assert info["repo_url"] == "https://huggingface.co/nomic-ai/CodeRankEmbed"
    assert info["is_finetune_of"] is None  # the base model itself
    assert info["query_prefix"] == ranker.QUERY_PREFIX


def test_get_model_info_short_name_no_repo_url(monkeypatch):
    monkeypatch.setattr(ranker, "MODEL_NAME", "local-model")
    info = ranker.get_model_info()
    assert info["name"] == "local-model"
    assert info["repo_url"] is None


def test_get_model_info_known_finetune(monkeypatch):
    # The task spec: "is_finetune_of = 'nomic-ai/CodeRankEmbed' when default fine-tuned model"
    monkeypatch.setattr(ranker, "MODEL_NAME", "donggcao18/swerankembed-small-neg8")
    info = ranker.get_model_info()
    assert info["is_finetune_of"] == "nomic-ai/CodeRankEmbed"


def test_get_model_info_device_none_when_not_loaded(monkeypatch):
    monkeypatch.setattr(ranker, "_retriever", None)
    info = ranker.get_model_info()
    assert info["device"] is None
    assert info["dtype"] is None


def test_is_model_loaded_false_initially(monkeypatch):
    monkeypatch.setattr(ranker, "_retriever", None)
    assert ranker.is_model_loaded() is False


def test_is_model_loaded_true(monkeypatch):
    monkeypatch.setattr(ranker, "_retriever", object())
    assert ranker.is_model_loaded() is True


# ---------- compute_score_distribution ----------

def test_compute_score_distribution_none_for_empty():
    assert ranker.compute_score_distribution(np.array([]), top_k=10) is None


def test_compute_score_distribution_single_value():
    scores = np.array([0.75])
    out = ranker.compute_score_distribution(scores, top_k=10)
    assert out["count"] == 1
    assert out["min"] == out["max"] == 0.75
    assert out["mean"] == 0.75
    assert out["median"] == 0.75
    assert out["p25"] == out["p75"] == out["p95"] == 0.75
    # std is 0 when only one value (no NaN)
    assert out["std"] == 0.0
    # top1-top2 gap is None when fewer than 2 values
    assert out["top1_minus_top2_gap"] is None
    # histogram still produces some bucket(s) — at least one
    assert len(out["histogram"]) >= 1
    # every bucket has count >= 0; sum of bucket counts equals count
    assert sum(b["count"] for b in out["histogram"]) == 1


def test_compute_score_distribution_all_equal():
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    out = ranker.compute_score_distribution(scores, top_k=10)
    assert out["count"] == 4
    assert out["min"] == out["max"] == 0.5
    assert out["std"] == 0.0
    # top1_minus_top2_gap is None when all scores equal
    assert out["top1_minus_top2_gap"] is None


def test_compute_score_distribution_all_equal_histogram():
    """When every score is the same, the histogram must collapse to exactly one
    bucket pinned at that value — not silently fall back to numpy's default
    ``[0, 1]`` range because ``range=(s_min, s_max)`` had equal endpoints."""
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    out = ranker.compute_score_distribution(scores, top_k=10)
    hist = out["histogram"]
    # Exactly one bucket, pinned at the actual score value.
    assert len(hist) == 1
    bucket = hist[0]
    assert bucket["start"] == 0.5
    assert bucket["end"] == 0.5
    assert bucket["count"] == len(scores)
    # All scores fall in this bucket, so it must contain every top-k score.
    assert bucket["contains_top_k"] is True


def test_compute_score_distribution_basic():
    scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.2, 0.4, 0.6, 0.8, 0.95, 0.55, 0.65])
    out = ranker.compute_score_distribution(scores, top_k=5, bins=4)
    assert out["count"] == 12
    assert out["min"] == pytest.approx(0.1)
    assert out["max"] == pytest.approx(0.95)
    assert out["median"] > out["mean"] - 1.0  # sane median vs mean
    # top-1 minus top-2 gap computed from highest two
    assert out["top1_minus_top2_gap"] is not None
    assert out["top1_minus_top2_gap"] == pytest.approx(0.95 - 0.9)
    # histogram bucket counts sum to count
    assert sum(b["count"] for b in out["histogram"]) == 12
    # bucket ranges are monotonically non-decreasing
    starts = [b["start"] for b in out["histogram"]]
    ends = [b["end"] for b in out["histogram"]]
    assert all(s <= e for s, e in zip(starts, ends))


def test_compute_score_distribution_marks_top_k_bucket():
    scores = np.linspace(0.0, 1.0, 20)
    out = ranker.compute_score_distribution(scores, top_k=3, bins=5)
    contains = [b["contains_top_k"] for b in out["histogram"]]
    assert any(contains), "at least one bucket should be marked as containing top-k"


def test_compute_score_distribution_handles_small_bins():
    # fewer unique scores than bins — should not raise
    scores = np.array([0.1, 0.2, 0.3])
    out = ranker.compute_score_distribution(scores, top_k=2, bins=10)
    assert out["count"] == 3
    assert sum(b["count"] for b in out["histogram"]) == 3
