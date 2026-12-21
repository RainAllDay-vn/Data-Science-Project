"""The API contract: exactly what the frontend sends and receives.

If you change a field here, update app/frontend/src too.
"""

from pydantic import BaseModel, Field


class FunctionsRequest(BaseModel):
    pr_url: str = Field(examples=["https://github.com/psf/requests/pull/6767"])
    top_k: int = Field(default=10, ge=1, le=50)
    include_model_text: bool = False
    include_ground_truth: bool = True
    request_id: str | None = None


class PullRequestInfo(BaseModel):
    owner: str
    repo: str
    number: int
    title: str
    body: str
    html_url: str
    state: str
    merged: bool
    base_ref: str = Field(description="Branch the PR was merged into, e.g. 'main'")
    base_sha: str = Field(description="Commit the PR started from; functions come from this version")


class FunctionInfo(BaseModel):
    id: str = Field(description="Same id as the training data (step 5): file.py/Class/method")
    name: str
    class_name: str | None
    file: str
    start_line: int
    end_line: int
    code: str
    source_url: str
    rank: int = Field(description="1 = most likely to need changing for this PR")
    score: float = Field(description="Similarity between the PR text and the function (higher = more likely)")
    model_text: str | None = None
    is_ground_truth: bool | None = None


class SkippedFile(BaseModel):
    file: str
    reason: str
    detail: str | None = None


class Stats(BaseModel):
    python_files: int
    skipped_files: int
    test_files_excluded: int = Field(description="Test files are not candidates, same as in training")
    function_count: int
    skipped_too_big: int = 0
    skipped_invalid_python: int = 0
    skipped_other: int = 0
    async_functions_skipped: int = 0
    classes_seen: int = 0
    skipped_files_sample: list[SkippedFile] = Field(default_factory=list)


class CacheStatus(BaseModel):
    functions_cached: bool
    embeddings_cached: bool
    model_loaded: bool


class ModelInfo(BaseModel):
    name: str
    is_finetune_of: str | None = None
    repo_url: str | None = None
    device: str | None = None
    dtype: str | None = None
    query_prefix: str


class QueryInfo(BaseModel):
    prefix: str
    title: str
    body: str
    text: str
    title_chars: int
    body_chars: int
    total_chars: int


class HistogramBucket(BaseModel):
    start: float
    end: float
    count: int
    contains_top_k: bool


class ScoreDistribution(BaseModel):
    count: int
    min: float
    max: float
    mean: float
    std: float
    median: float
    p25: float
    p75: float
    p95: float
    top1_minus_top2_gap: float | None = None
    histogram: list[HistogramBucket]


class PipelineStep(BaseModel):
    key: str
    title: str
    status: str = Field(description='"done"|"cached"|"skipped"|"error"')
    duration_ms: int
    summary: str
    details: dict


class MatchedFunction(BaseModel):
    id: str
    file: str
    name: str
    class_name: str | None = None
    rank: int | None = None
    score: float | None = None


class GroundTruthResult(BaseModel):
    status: str = Field(description='"available"|"not_merged"|"unavailable"|"no_python_changes"')
    reason: str | None = None
    changed_files_count: int = 0
    changed_python_files: list[str] = []
    matched_function_ids: list[str] = []
    matched_functions: list[MatchedFunction] = []
    unmatched_files: list[str] = []
    hits_at_1: bool | None = None
    hits_at_3: bool | None = None
    hits_at_5: bool | None = None
    hits_at_10: bool | None = None
    first_hit_rank: int | None = None
    reciprocal_rank: float | None = None
    positive_count: int = 0


class CacheEntry(BaseModel):
    owner: str
    repo: str
    sha: str
    version: int
    has_functions: bool
    embedding_models: list[str]
    size_bytes: int


class CacheInfoResponse(BaseModel):
    entries: list[CacheEntry]
    total_bytes: int
    entry_count: int


class CacheDeleteResponse(BaseModel):
    status: str
    target: str
    deleted_files: int
    freed_bytes: int


class FunctionsResponse(BaseModel):
    pull_request: PullRequestInfo
    stats: Stats
    cached: bool = Field(description="True if this repo version was already downloaded before")
    model: str = Field(description="Model that ranked the functions")
    functions: list[FunctionInfo] = Field(description="The top functions, best first (not all of them)")
    cache: CacheStatus
    timings_ms: dict[str, int]
    model_info: ModelInfo
    query: QueryInfo
    score_distribution: ScoreDistribution | None = None
    pipeline_steps: list[PipelineStep]
    ground_truth: GroundTruthResult | None = None
