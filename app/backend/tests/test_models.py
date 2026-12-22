"""Tests for extended Pydantic models (P1 #1, #2, #4, #5)."""

import pytest
from pydantic import ValidationError

from app.models import (
    CacheDeleteResponse,
    CacheEntry,
    CacheInfoResponse,
    CacheStatus,
    FunctionInfo,
    FunctionsRequest,
    FunctionsResponse,
    GroundTruthResult,
    HistogramBucket,
    MatchedFunction,
    ModelInfo,
    PipelineStep,
    QueryInfo,
    ScoreDistribution,
    SkippedFile,
    Stats,
)


def test_functions_request_defaults():
    """Default values for the new optional fields match the spec."""
    req = FunctionsRequest(pr_url="https://github.com/o/r/pull/1")
    assert req.top_k == 10
    assert req.include_model_text is False
    assert req.include_ground_truth is True
    assert req.request_id is None


def test_functions_request_honors_overrides():
    req = FunctionsRequest(
        pr_url="https://github.com/o/r/pull/1",
        top_k=25,
        include_model_text=True,
        include_ground_truth=False,
        request_id="req-123",
    )
    assert (req.top_k, req.include_model_text, req.include_ground_truth, req.request_id) == (
        25,
        True,
        False,
        "req-123",
    )


@pytest.mark.parametrize("bad", [0, -1, 51, 999])
def test_functions_request_top_k_bounds(bad):
    with pytest.raises(ValidationError):
        FunctionsRequest(pr_url="https://github.com/o/r/pull/1", top_k=bad)


def test_function_info_accepts_ground_truth_fields():
    f = FunctionInfo(
        id="pkg/m.py/f",
        name="f",
        class_name=None,
        file="m.py",
        start_line=1,
        end_line=2,
        code="def f(): pass",
        source_url="https://example/m.py#L1-L2",
        rank=1,
        score=0.9,
        model_text="<model>",
        is_ground_truth=True,
    )
    assert f.model_text == "<model>"
    assert f.is_ground_truth is True


def test_function_info_ground_truth_fields_optional():
    f = FunctionInfo(
        id="pkg/m.py/f",
        name="f",
        class_name=None,
        file="m.py",
        start_line=1,
        end_line=2,
        code="def f(): pass",
        source_url="https://example/m.py#L1-L2",
        rank=1,
        score=0.5,
    )
    assert f.model_text is None
    assert f.is_ground_truth is None


def test_stats_default_new_fields():
    s = Stats(python_files=1, skipped_files=0, test_files_excluded=0, function_count=1)
    assert s.skipped_too_big == 0
    assert s.skipped_invalid_python == 0
    assert s.skipped_other == 0
    assert s.async_functions_skipped == 0
    assert s.classes_seen == 0
    assert s.skipped_files_sample == []


def test_stats_accepts_skipped_file_sample():
    s = Stats(
        python_files=2,
        skipped_files=1,
        test_files_excluded=0,
        function_count=0,
        skipped_too_big=1,
        skipped_invalid_python=0,
        skipped_other=0,
        async_functions_skipped=0,
        classes_seen=0,
        skipped_files_sample=[
            SkippedFile(file="big.py", reason="too_big", detail="600KB"),
        ],
    )
    assert s.skipped_files_sample[0].file == "big.py"
    assert s.skipped_files_sample[0].reason == "too_big"
    assert s.skipped_files_sample[0].detail == "600KB"


def test_cache_status():
    cs = CacheStatus(functions_cached=True, embeddings_cached=False, model_loaded=True)
    assert (cs.functions_cached, cs.embeddings_cached, cs.model_loaded) == (True, False, True)


def test_model_info_required_and_optional():
    mi = ModelInfo(name="foo/bar", query_prefix="q:")
    assert mi.is_finetune_of is None
    assert mi.repo_url is None
    assert mi.device is None
    assert mi.dtype is None


def test_query_info_field_counts():
    q = QueryInfo(
        prefix="Represent this query for searching relevant code: ",
        title="Hello",
        body="World\n",
        text="Represent this query for searching relevant code: Hello\nWorld\n",
        title_chars=5,
        body_chars=6,
        total_chars=56,
    )
    assert q.title == "Hello"
    assert q.body == "World\n"


def test_histogram_bucket_and_score_distribution():
    buckets = [
        HistogramBucket(start=0.0, end=0.5, count=2, contains_top_k=False),
        HistogramBucket(start=0.5, end=1.0, count=3, contains_top_k=True),
    ]
    sd = ScoreDistribution(
        count=5,
        min=0.1,
        max=0.99,
        mean=0.55,
        std=0.2,
        median=0.6,
        p25=0.3,
        p75=0.8,
        p95=0.95,
        top1_minus_top2_gap=0.05,
        histogram=buckets,
    )
    assert sd.histogram[1].contains_top_k is True
    assert sd.top1_minus_top2_gap == 0.05


def test_pipeline_step_status_enum_like():
    step = PipelineStep(
        key="fetch_pr",
        title="Fetch PR",
        status="done",
        duration_ms=120,
        summary="ok",
        details={},
    )
    assert step.status == "done"


def test_matched_function():
    mf = MatchedFunction(
        id="pkg/m.py/f",
        file="m.py",
        name="f",
        class_name="C",
        rank=2,
        score=0.7,
    )
    assert mf.rank == 2


def test_ground_truth_result_statuses():
    for status in ("available", "not_merged", "unavailable", "no_python_changes"):
        gt = GroundTruthResult(status=status)
        assert gt.status == status
        assert gt.changed_files_count == 0
        assert gt.changed_python_files == []
        assert gt.matched_function_ids == []
        assert gt.matched_functions == []
        assert gt.unmatched_files == []
        assert gt.positive_count == 0


def test_ground_truth_result_full():
    gt = GroundTruthResult(
        status="available",
        reason=None,
        changed_files_count=2,
        changed_python_files=["a.py", "b.py"],
        matched_function_ids=["a.py/f", "b.py/g"],
        matched_functions=[
            MatchedFunction(id="a.py/f", file="a.py", name="f", rank=1, score=0.9),
        ],
        unmatched_files=[],
        hits_at_1=True,
        hits_at_3=True,
        hits_at_5=True,
        hits_at_10=True,
        first_hit_rank=1,
        reciprocal_rank=1.0,
        positive_count=2,
    )
    assert gt.hits_at_1 is True
    assert gt.reciprocal_rank == 1.0


def test_cache_entry_and_info_response():
    entries = [
        CacheEntry(
            owner="o",
            repo="r",
            sha="abc",
            version=2,
            has_functions=True,
            embedding_models=["model1"],
            size_bytes=1024,
        ),
    ]
    info = CacheInfoResponse(entries=entries, total_bytes=1024, entry_count=1)
    assert info.entry_count == 1
    assert info.entries[0].embedding_models == ["model1"]


def test_cache_delete_response():
    resp = CacheDeleteResponse(
        status="cleared",
        target="all",
        deleted_files=3,
        freed_bytes=4096,
    )
    assert resp.freed_bytes == 4096


def test_functions_response_full_shape():
    """FunctionsResponse exposes the new fields and remains compatible."""
    resp = FunctionsResponse(
        pull_request={
            "owner": "o",
            "repo": "r",
            "number": 1,
            "title": "t",
            "body": "",
            "html_url": "u",
            "state": "closed",
            "merged": True,
            "base_ref": "main",
            "base_sha": "abc",
        },
        stats={
            "python_files": 1,
            "skipped_files": 0,
            "test_files_excluded": 0,
            "function_count": 1,
        },
        cached=False,
        model="foo/bar",
        functions=[],
        cache=CacheStatus(functions_cached=False, embeddings_cached=False, model_loaded=False),
        timings_ms={"fetch_pr": 12},
        model_info=ModelInfo(name="foo/bar", query_prefix="q:"),
        query=QueryInfo(
            prefix="q:",
            title="",
            body="",
            text="q:",
            title_chars=0,
            body_chars=0,
            total_chars=2,
        ),
        score_distribution=None,
        pipeline_steps=[],
        ground_truth=None,
    )
    assert resp.timings_ms == {"fetch_pr": 12}
    assert resp.cache.model_loaded is False
    assert resp.score_distribution is None


def test_functions_response_score_distribution_optional():
    """score_distribution and ground_truth default to None when omitted."""
    resp = FunctionsResponse(
        pull_request={
            "owner": "o", "repo": "r", "number": 1, "title": "t", "body": "",
            "html_url": "u", "state": "closed", "merged": True,
            "base_ref": "main", "base_sha": "abc",
        },
        stats={"python_files": 0, "skipped_files": 0, "test_files_excluded": 0, "function_count": 0},
        cached=False,
        model="m",
        functions=[],
        cache=CacheStatus(functions_cached=False, embeddings_cached=False, model_loaded=False),
        timings_ms={},
        model_info=ModelInfo(name="m", query_prefix="q:"),
        query=QueryInfo(prefix="q:", title="", body="", text="q:", title_chars=0, body_chars=0, total_chars=2),
        pipeline_steps=[],
    )
    assert resp.score_distribution is None
    assert resp.ground_truth is None
