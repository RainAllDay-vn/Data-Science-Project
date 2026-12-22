"""Talking to GitHub: read a pull request and download the code it was based on."""

import os
import re
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

API = "https://api.github.com"
MAX_DOWNLOAD_BYTES = 500 * 1024 * 1024  # refuse repositories bigger than 500 MB

PR_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)(?:[/?#].*)?$"
)


class GitHubError(Exception):
    """An error with a message that is safe to show to the user."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


@dataclass
class PullRequest:
    owner: str
    repo: str
    number: int
    title: str
    body: str
    html_url: str
    state: str
    merged: bool
    base_ref: str
    base_sha: str


def parse_pr_url(url: str) -> tuple[str, str, int]:
    """'https://github.com/psf/requests/pull/6767' -> ('psf', 'requests', 6767)."""
    match = PR_URL_RE.match(url.strip())
    if not match:
        raise GitHubError(
            "That doesn't look like a GitHub pull request link. "
            "Expected something like https://github.com/owner/repo/pull/123",
            status_code=400,
        )
    owner, repo, number = match.groups()
    return owner, repo, int(number)


def _headers() -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    token = os.getenv("GITHUB_TOKEN")
    if token and token != "your_github_token_here":
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _raise_for_status(resp: requests.Response, what: str) -> None:
    if resp.ok:
        return
    if resp.status_code == 404:
        raise GitHubError(f"{what} not found. It may be private or the link may be wrong.", 404)
    if resp.status_code in (403, 429) and resp.headers.get("X-RateLimit-Remaining") == "0":
        raise GitHubError(
            "GitHub rate limit reached. Add a GITHUB_TOKEN to the .env file or try again later.",
            429,
        )
    raise GitHubError(f"GitHub returned an error ({resp.status_code}) for {what}.", 502)


def get_pull_request(owner: str, repo: str, number: int) -> PullRequest:
    """Fetch pull request details from the GitHub API."""
    try:
        resp = requests.get(
            f"{API}/repos/{owner}/{repo}/pulls/{number}", headers=_headers(), timeout=30
        )
    except requests.RequestException as exc:
        raise GitHubError(f"Could not reach GitHub: {exc}") from exc
    _raise_for_status(resp, f"Pull request {owner}/{repo}#{number}")
    data = resp.json()
    return PullRequest(
        owner=owner,
        repo=repo,
        number=number,
        title=data.get("title") or "",
        body=data.get("body") or "",
        html_url=data.get("html_url") or "",
        state=data.get("state") or "",
        merged=bool(data.get("merged_at")),
        base_ref=data["base"]["ref"],
        base_sha=data["base"]["sha"],
    )


def download_snapshot(
    owner: str,
    repo: str,
    sha: str,
    dest: Path,
    on_progress: "Optional[callable]" = None,  # noqa: F821 — kept loose for typing
) -> Path:
    """Download the repository at commit `sha` and unpack it into `dest`.

    Uses GitHub's tarball download, which contains only that one version of the
    code (no git history), so it is much smaller and faster than a full clone.

    ``on_progress`` is an optional callable invoked once with
    ``("download_repo", "running", "...")`` before the download and once with
    ``status="done"`` after — purely for SSE progress reporting.
    """
    from typing import Optional  # local import keeps module surface minimal

    progress_cb = on_progress
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    if progress_cb is not None:
        progress_cb(
            "download_repo", "running", f"Downloading {owner}/{repo} @ {sha[:7]}",
            percent=None, detail=None,
        )
    try:
        resp = requests.get(
            f"{API}/repos/{owner}/{repo}/tarball/{sha}",
            headers=_headers(),
            stream=True,
            timeout=(10, 120),
        )
    except requests.RequestException as exc:
        raise GitHubError(f"Could not download the repository: {exc}") from exc
    _raise_for_status(resp, f"Repository {owner}/{repo}")

    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "repo.tar.gz"
        size = 0
        with resp, open(archive, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise GitHubError("Repository is too large (over 500 MB).", 413)
                f.write(chunk)

        extract_dir = Path(tmp) / "extracted"
        with tarfile.open(archive, "r:gz") as tar:
            # filter="data" blocks unsafe paths (e.g. ../ or absolute paths) in the archive
            tar.extractall(extract_dir, filter="data")

        # The archive contains a single top folder like "owner-repo-abc1234/"
        top_level = [p for p in extract_dir.iterdir() if p.is_dir()]
        source = top_level[0] if len(top_level) == 1 else extract_dir
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(source), str(dest))
    if progress_cb is not None:
        progress_cb(
            "download_repo", "done",
            f"Downloaded {owner}/{repo} @ {sha[:7]}",
            percent=None, detail=None,
        )
    return dest


def _has_next_link(link_header: str) -> bool:
    """Return True when GitHub's Link header advertises a next page."""
    if not link_header:
        return False
    return 'rel="next"' in link_header


def get_pull_request_files(
    owner: str, repo: str, number: int, max_pages: int = 3
) -> list[dict]:
    """List every file changed by a pull request, paginated.

    `per_page=100` keeps the request count low, and `max_pages` caps the total
    so very large PRs do not exhaust the rate limit just for diagnostics.
    """
    files: list[dict] = []
    page = 1
    while page <= max_pages:
        try:
            resp = requests.get(
                f"{API}/repos/{owner}/{repo}/pulls/{number}/files",
                headers=_headers(),
                timeout=30,
                params={"per_page": 100, "page": page},
            )
        except requests.RequestException as exc:
            raise GitHubError(f"Could not reach GitHub: {exc}") from exc
        _raise_for_status(resp, f"Pull request {owner}/{repo}#{number} files")
        files.extend(resp.json() or [])
        if not _has_next_link(resp.headers.get("Link", "")):
            break
        page += 1
    return files
