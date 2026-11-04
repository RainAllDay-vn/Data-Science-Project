#!/usr/bin/env python3

"""Central GitHub API client with per-endpoint JSONL request logging"""

from __future__ import annotations

import json
import logging
import os
import random
import threading
import time
from datetime import datetime, timezone
from typing import Iterator, Optional
from urllib.parse import urlencode

import requests
from fastcore.basics import AttrDict
from fastcore.xtras import dict2obj


class GitHubAPIError(Exception):
    """Base exception for GitHub API errors"""

    def __init__(self, message: str, response: Optional[requests.Response] = None):
        super().__init__(message)
        self.response = response


class HTTP403ForbiddenError(GitHubAPIError):
    """Raised when GitHub returns HTTP 403 (e.g. rate limit or forbidden)"""

    pass


class HTTP429TooManyRequestsError(HTTP403ForbiddenError):
    """Raised when GitHub returns HTTP 429 (Too Many Requests / Secondary Rate Limit)"""

    pass


class TokenExpiredOrInvalidError(GitHubAPIError):
    """Raised when GitHub returns HTTP 401 or HTTP 403 indicating the token is expired or invalid"""

    pass


class HTTP404NotFoundError(GitHubAPIError):
    """Raised when GitHub returns HTTP 404 (not found)"""

    pass


class HTTP410GoneError(GitHubAPIError):
    """Raised when GitHub returns HTTP 410 (resource gone, e.g. deleted issue)"""

    pass

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_LOG_DIR = os.path.join(PROJECT_ROOT, "data", "logs")

_REST_BASE = "https://api.github.com"
_GRAPHQL_URL = "https://api.github.com/graphql"
_TIMEOUT = 60.0

_log_lock = threading.Lock()
_log_files: dict[str, object] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _slug_category(method: str, url: str) -> str:
    """Fallback category for unknown URLs: numeric and 40-hex path segments become placeholders"""
    path = (
        url.split("?", 1)[0]
        .replace("https://api.github.com", "")
        .replace("https://github.com", "")
    )
    parts = []
    for seg in path.strip("/").split("/"):
        if seg.isdigit():
            parts.append("{n}")
        elif len(seg) == 40 and all(c in "0123456789abcdef" for c in seg):
            parts.append("{sha}")
        else:
            parts.append(seg)
    return f"{method.lower()}_" + "_".join(parts).strip("_")


def _write_log(category: str, record: dict) -> None:
    """Append one JSON line to the category log file (safe across threads/processes)"""
    line = json.dumps(record, default=str)
    with _log_lock:
        f = _log_files.get(category)
        if f is None:
            os.makedirs(DEFAULT_LOG_DIR, exist_ok=True)
            f = open(
                os.path.join(DEFAULT_LOG_DIR, f"{category}.jsonl"),
                "a",
                encoding="utf-8",
            )
            _log_files[category] = f
        f.write(line + "\n")
        f.flush()


class GitHubClient:
    """GitHub REST/GraphQL client. Every HTTP call goes through `_request`,
    which logs ts/pid/method/url/body/status/duration to data/logs/<category>.jsonl"""

    def __init__(self, token: Optional[str] = None):
        self.token = token
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github.v3+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )
        if token:
            self.session.headers["Authorization"] = f"token {token}"

    def close(self) -> None:
        self.session.close()

    # ------------------------------------------------------------------ core

    def _request(
        self,
        method: str,
        url: str,
        *,
        params: Optional[dict] = None,
        body: Optional[dict] = None,
        category: Optional[str] = None,
    ) -> requests.Response:
        """
        Shared private request method: logs then executes

        Args:
            method (str): HTTP verb
            url (str): absolute URL (query params excluded)
            params (dict): query parameters
            body (dict): JSON body (e.g. GraphQL query)
            category (str): log file category; derived from URL if omitted
        Return:
            resp (requests.Response): raw response
        """
        full_url = f"{url}?{urlencode(params)}" if params else url
        if category is None:
            category = _slug_category(method, full_url)
        skip_log = "/rate_limit" in full_url

        max_retries = 5
        resp = None

        for attempt in range(max_retries):
            start = time.perf_counter()
            try:
                resp = self.session.request(
                    method, url, params=params, json=body, timeout=_TIMEOUT
                )
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                if attempt == max_retries - 1:
                    raise
                backoff = round(random.uniform(3.0, 5.0), 2)
                logger.warning(
                    f"Transient network error for {full_url}: {e}. Retrying in {backoff:.2f}s (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(backoff)
                continue

            # Retry on 429 Too Many Requests (rate limiting)
            if resp.status_code == 429 and attempt < max_retries - 1:
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait_time = int(retry_after) + round(random.uniform(3.0, 5.0), 2)
                else:
                    wait_time = round(random.uniform(3.0, 5.0), 2)
                logger.warning(
                    f"GitHub API returned 429 Too Many Requests for {full_url}. "
                    f"Retrying in {wait_time:.2f}s (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(wait_time)
                continue

            # Retry on transient server errors (500, 502, 503, 504)
            if resp.status_code in (500, 502, 503, 504) and attempt < max_retries - 1:
                backoff = round(random.uniform(3.0, 5.0), 2)
                logger.warning(
                    f"GitHub API returned {resp.status_code} for {full_url}. Retrying in {backoff:.2f}s (attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(backoff)
                continue

            break

        if not skip_log and resp is not None:
            try:
                response = resp.json()
            except ValueError:
                response = resp.text
            _write_log(
                category,
                {
                    "method": method,
                    "url": full_url,
                    "body": body,
                    "timestamp": _now_iso(),
                    "response": response,
                },
            )
        if resp.status_code == 404:
            raise HTTP404NotFoundError(full_url, response=resp)
        if resp.status_code == 410:
            raise HTTP410GoneError(full_url, response=resp)
        if resp.status_code == 401:
            raise TokenExpiredOrInvalidError(
                f"GitHub token is invalid or expired (401 Unauthorized) for {full_url}: {resp.text[:300]}",
                response=resp,
            )
        if resp.status_code == 429:
            raise HTTP429TooManyRequestsError(
                f"GitHub API returned 429 Too Many Requests for {full_url}: {resp.text[:300]}",
                response=resp,
            )
        if resp.status_code == 403:
            err_text = resp.text.lower()
            is_rate_limit = False
            if "rate limit" in err_text or "secondary rate limit" in err_text:
                is_rate_limit = True
            elif "x-ratelimit-remaining" in resp.headers and resp.headers.get("x-ratelimit-remaining") == "0":
                is_rate_limit = True
            elif "retry-after" in resp.headers:
                is_rate_limit = True

            if not is_rate_limit and (
                "bad credentials" in err_text
                or "personal access token" in err_text
                or "must authenticate" in err_text
                or "requires authentication" in err_text
            ):
                raise TokenExpiredOrInvalidError(
                    f"GitHub token is invalid or expired (403 Forbidden) for {full_url}: {resp.text[:300]}",
                    response=resp,
                )
            raise HTTP403ForbiddenError(full_url, response=resp)
        if resp.status_code >= 400:
            raise Exception(
                f"GitHub API returned {resp.status_code} for {full_url}: {resp.text[:500]}"
            )
        return resp

    def _json(
        self,
        method: str,
        url: str,
        *,
        params: Optional[dict] = None,
        body: Optional[dict] = None,
        category: Optional[str] = None,
    ) -> AttrDict | None:
        """Request returning JSON decoded into attribute-accessible objects"""
        resp = self._request(
            method, url, params=params, body=body, category=category
        )
        if not resp.content:
            return None
        return dict2obj(resp.json())

    def _get_all(
        self,
        category: str,
        path: str,
        *,
        per_page: int = 100,
        num_pages: Optional[int] = None,
        quiet: bool = False,
        **kwargs,
    ) -> Iterator:
        """
        Paginated GET over a REST path, yielding all values

        Args:
            category (str): log file category
            path (str): API path, e.g. `/repos/{owner}/{repo}/pulls`
            per_page (int): number of values to return per page
            num_pages (int): number of pages to return
            quiet (bool): whether to print progress
            **kwargs: query parameters to pass to the endpoint
        """
        page = 1
        params = {"per_page": per_page, **kwargs}
        values = []
        while True:
            try:
                resp = self._request(
                    "GET",
                    f"{_REST_BASE}{path}",
                    params={**params, "page": page},
                    category=category,
                )
                values = dict2obj(resp.json()) if resp.content else []
                yield from values
                if len(values) == 0:
                    break
                if not quiet:
                    rl = self.rate_limit()
                    rem = (
                        rl.resources.core.remaining
                        if rl and hasattr(rl, "resources") and hasattr(rl.resources, "core")
                        else "unknown"
                    )
                    logger.info(
                        f"[{path}] Processed page {page} ({per_page} values per page). "
                        f"Remaining calls: {rem}"
                    )
                if num_pages is not None and page >= num_pages:
                    break
                page += 1
            except HTTP403ForbiddenError as e:
                logger.warning(f"[{path}] Rate limited on page {page}, waiting for reset...")
                self._wait_for_rate_limit(e.response)
            except HTTP404NotFoundError:
                logger.warning(f"[{path}] Endpoint not found (404), stopping pagination")
                break
            except Exception as e:
                logger.error(f"[{path}] Error processing page {page} - {e}")
                break
        if not quiet:
            logger.info(
                f"[{path}] Processed {(page - 1) * per_page + len(values)} values"
            )

    def _wait_for_rate_limit(self, resp: Optional[requests.Response] = None) -> None:
        """Block until the token's core rate limit has remaining calls or secondary rate limit cools down"""
        if resp is not None:
            err_text = resp.text.lower() if hasattr(resp, "text") else ""
            if "bad credentials" in err_text or "personal access token" in err_text:
                raise TokenExpiredOrInvalidError(
                    f"GitHub token is invalid or expired: {resp.text[:200]}", response=resp
                )

        if resp is not None and "Retry-After" in resp.headers:
            try:
                wait_sec = int(resp.headers["Retry-After"]) + 5
                logger.warning(
                    f"Secondary rate limit hit (Retry-After header). Waiting {wait_sec}s..."
                )
                time.sleep(wait_sec)
                return
            except (ValueError, TypeError):
                pass

        if resp is not None and getattr(resp, "status_code", None) == 429:
            logger.warning(
                "Secondary rate limit / 429 hit without Retry-After header. Cooling down for 60s..."
            )
            time.sleep(60)
            return

        retries_without_core = 0
        while True:
            rl = self.rate_limit()
            core = getattr(getattr(rl, "resources", None), "core", None)
            if core is not None and getattr(core, "remaining", 0) > 0:
                return

            reset_ts = getattr(core, "reset", None) if core else None
            if reset_ts:
                wait_sec = max(5, int(reset_ts - time.time()) + 5)
                reset_utc = datetime.fromtimestamp(reset_ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                logger.warning(
                    f"Rate limit exhausted ({getattr(core, 'remaining', 0)}/{getattr(core, 'limit', 0)}). "
                    f"Waiting {wait_sec}s until reset at {reset_utc}..."
                )
                time.sleep(wait_sec)
            else:
                retries_without_core += 1
                if retries_without_core > 3:
                    raise TokenExpiredOrInvalidError(
                        "Unable to read valid rate limit info after multiple attempts. Token may be invalid or expired."
                    )
                logger.warning(
                    f"Rate limit exhausted or unreadable, waiting 10s before retrying (attempt {retries_without_core}/3)..."
                )
                time.sleep(10)

    # ------------------------------------------------------------ REST: repos

    def get_repo(self, owner: str, name: str) -> AttrDict | None:
        """Fetch repository metadata; returns None if not found"""
        while True:
            try:
                return self._json(
                    "GET", f"{_REST_BASE}/repos/{owner}/{name}", category="repos_get"
                )
            except HTTP403ForbiddenError as e:
                self._wait_for_rate_limit(e.response)
            except HTTP404NotFoundError:
                return None

    # ------------------------------------------------------------ REST: pulls

    def list_pulls(
        self,
        owner: str,
        name: str,
        per_page: int = 100,
        num_pages: Optional[int] = None,
        direction: str = "desc",
        sort: str = "created",
        state: str = "closed",
        quiet: bool = False,
    ) -> Iterator:
        """Iterate over all pull requests of a repository"""
        return self._get_all(
            "pulls_list",
            f"/repos/{owner}/{name}/pulls",
            per_page=per_page,
            num_pages=num_pages,
            direction=direction,
            sort=sort,
            state=state,
            quiet=quiet,
        )

    def list_pull_commits(
        self,
        owner: str,
        name: str,
        pull_number: int,
        per_page: int = 100,
        num_pages: Optional[int] = None,
        quiet: bool = False,
    ) -> Iterator:
        """Iterate over all commits of a pull request"""
        return self._get_all(
            "pulls_list_commits",
            f"/repos/{owner}/{name}/pulls/{pull_number}/commits",
            per_page=per_page,
            num_pages=num_pages,
            quiet=quiet,
        )

    def get_diff(self, url: str) -> str:
        """Fetch a PR diff text (e.g. `pull["diff_url"]`)"""
        while True:
            try:
                return self._request("GET", url, category="pull_diff").text
            except HTTP403ForbiddenError as e:
                self._wait_for_rate_limit(e.response)

    # ------------------------------------------------------------ REST: issues

    def get_issue(self, owner: str, name: str, issue_number: int) -> AttrDict | None:
        """Fetch a single issue; returns None if not found"""
        while True:
            try:
                return self._json(
                    "GET",
                    f"{_REST_BASE}/repos/{owner}/{name}/issues/{issue_number}",
                    category="issues_get",
                )
            except HTTP403ForbiddenError as e:
                self._wait_for_rate_limit(e.response)
            except (HTTP404NotFoundError, HTTP410GoneError):
                # 404: issue not found; 410: issue deleted (e.g. by author
                # or by GitHub). Both mean the issue is permanently
                # unavailable, so skip it instead of crashing the build.
                return None

    def list_issues(
        self,
        owner: str,
        name: str,
        per_page: int = 100,
        num_pages: Optional[int] = None,
        direction: str = "desc",
        sort: str = "created",
        state: str = "closed",
        quiet: bool = False,
    ) -> Iterator:
        """Iterate over all issues of a repository (includes PRs, mirroring the REST endpoint)"""
        return self._get_all(
            "issues_list",
            f"/repos/{owner}/{name}/issues",
            per_page=per_page,
            num_pages=num_pages,
            direction=direction,
            sort=sort,
            state=state,
            quiet=quiet,
        )

    def list_issue_comments(
        self,
        owner: str,
        name: str,
        issue_number: int,
        per_page: int = 100,
        num_pages: Optional[int] = None,
        quiet: bool = False,
    ) -> Iterator:
        """Iterate over all comments of an issue"""
        return self._get_all(
            "issues_list_comments",
            f"/repos/{owner}/{name}/issues/{issue_number}/comments",
            per_page=per_page,
            num_pages=num_pages,
            quiet=quiet,
        )

    # ------------------------------------------------------------ misc

    def rate_limit(self) -> AttrDict | None:
        """Fetch current rate limit (not logged)"""
        try:
            resp = self.session.get(f"{_REST_BASE}/rate_limit", timeout=_TIMEOUT)
            if resp.status_code == 401:
                raise TokenExpiredOrInvalidError(
                    f"GitHub token is invalid or expired (401 on /rate_limit): {resp.text[:200]}",
                    response=resp,
                )
            if not resp.content:
                return None
            return dict2obj(resp.json())
        except requests.exceptions.RequestException:
            return None

    def graphql(
        self, query: str, variables: Optional[dict] = None
    ) -> AttrDict | None:
        """POST a GraphQL query (request body is logged verbatim)"""
        return self._json(
            "POST",
            _GRAPHQL_URL,
            body={"query": query, "variables": variables or {}},
            category="graphql",
        )
