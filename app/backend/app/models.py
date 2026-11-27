"""The API contract: exactly what the frontend sends and receives.

If you change a field here, update app/frontend/src too.
"""

from pydantic import BaseModel, Field


class FunctionsRequest(BaseModel):
    pr_url: str = Field(examples=["https://github.com/psf/requests/pull/6767"])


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
    id: str = Field(description="Same format as the training data: file.py/Class/method")
    name: str
    class_name: str | None
    file: str
    start_line: int
    end_line: int
    code: str
    source_url: str
    # Filled in later, when the AI ranking model is ready.
    score: float | None = None


class Stats(BaseModel):
    python_files: int
    skipped_files: int
    function_count: int


class FunctionsResponse(BaseModel):
    pull_request: PullRequestInfo
    stats: Stats
    cached: bool = Field(description="True if this repo version was already downloaded before")
    functions: list[FunctionInfo]
