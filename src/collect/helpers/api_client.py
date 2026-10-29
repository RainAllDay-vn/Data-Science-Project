#!/usr/bin/env python3

"""Central GitHub API client with per-endpoint JSONL request logging"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Iterator, Optional
from urllib.parse import urlencode

import requests
from fastcore.basics import AttrDict
from fastcore.net import HTTP403ForbiddenError, HTTP404NotFoundError
from fastcore.xtras import dict2obj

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
        start = time.perf_counter()
        try:
            resp = self.session.request(
                method, url, params=params, json=body, timeout=_TIMEOUT
            )
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 1)
        if not skip_log:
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
            raise HTTP404NotFoundError(full_url)
        if resp.status_code == 403:
            raise HTTP403ForbiddenError(full_url)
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
                    logger.info(
                        f"[{path}] Processed page {page} ({per_page} values per page). "
                        f"Remaining calls: {rl.resources.core.remaining}"
                    )
                if num_pages is not None and page >= num_pages:
                    break
                page += 1
            except HTTP403ForbiddenError:
                logger.error(f"[{path}] Error processing page {page} - rate limited")
                while True:
                    rl = self.rate_limit()
                    if rl.resources.core.remaining > 0:
                        break
                    logger.info(
                        f"[{path}] Waiting for rate limit reset, "
                        f"checking again in 5 minutes"
                    )
                    time.sleep(60 * 5)
            except Exception as e:
                logger.error(f"[{path}] Error processing page {page} - {e}")
                break
        if not quiet:
            logger.info(
                f"[{path}] Processed {(page - 1) * per_page + len(values)} values"
            )

    def _wait_for_rate_limit(self) -> None:
        """Block until the token's core rate limit has remaining calls"""
        while True:
            rl = self.rate_limit()
            if rl is not None and rl.resources.core.remaining > 0:
                return
            logger.info("Rate limit exhausted, waiting 5 minutes before retrying")
            time.sleep(60 * 5)

    # ------------------------------------------------------------ REST: repos

    def get_repo(self, owner: str, name: str) -> AttrDict | None:
        """Fetch repository metadata; returns None if not found"""
        while True:
            try:
                return self._json(
                    "GET", f"{_REST_BASE}/repos/{owner}/{name}", category="repos_get"
                )
            except HTTP403ForbiddenError:
                self._wait_for_rate_limit()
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
        return self._request("GET", url, category="pull_diff").text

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
            except HTTP403ForbiddenError:
                self._wait_for_rate_limit()
            except HTTP404NotFoundError:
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
        resp = self.session.get(f"{_REST_BASE}/rate_limit", timeout=_TIMEOUT)
        if not resp.content:
            return None
        return dict2obj(resp.json())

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
