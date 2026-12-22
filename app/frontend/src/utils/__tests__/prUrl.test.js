// Tests for the GitHub PR URL helpers used by:
//   - the recent-searches chips ("owner/repo#123")
//   - defensive parsing of incoming URLs from localStorage / query strings

import { test } from "node:test";
import assert from "node:assert/strict";

import { parsePrUrl, formatPrLabel, canonicalPrUrl, PR_URL_RE } from "../prUrl.js";

test("parsePrUrl extracts owner, repo and number from a normal URL", () => {
  assert.deepEqual(parsePrUrl("https://github.com/psf/requests/pull/6767"), {
    owner: "psf",
    repo: "requests",
    number: 6767,
  });
});

test("parsePrUrl accepts www., trailing paths and query/fragment", () => {
  assert.deepEqual(parsePrUrl("https://www.github.com/a/b.c/pull/1/files"), {
    owner: "a",
    repo: "b.c",
    number: 1,
  });
  assert.deepEqual(parsePrUrl("http://github.com/a/b/pull/2?diff=split#discussion_r3"), {
    owner: "a",
    repo: "b",
    number: 2,
  });
});

test("parsePrUrl returns null for non-PR URLs", () => {
  assert.equal(parsePrUrl("https://github.com/a/b"), null);
  assert.equal(parsePrUrl("https://github.com/a/b/issues/1"), null);
  assert.equal(parsePrUrl("https://gitlab.com/a/b/pull/1"), null);
  assert.equal(parsePrUrl("not a url"), null);
  assert.equal(parsePrUrl(""), null);
  assert.equal(parsePrUrl(null), null);
});

test("formatPrLabel produces 'owner/repo#N'", () => {
  assert.equal(formatPrLabel({ owner: "psf", repo: "requests", number: 6767 }), "psf/requests#6767");
});

test("formatPrLabel works with a raw URL string too", () => {
  assert.equal(formatPrLabel("https://github.com/makinacorpus/easydict/pull/47"), "makinacorpus/easydict#47");
});

test("canonicalPrUrl strips fragments, query and trailing paths", () => {
  assert.equal(
    canonicalPrUrl("https://github.com/a/b/pull/1/files?diff=split#r3"),
    "https://github.com/a/b/pull/1"
  );
  assert.equal(canonicalPrUrl("HTTPS://github.com/a/b/pull/2"), "https://github.com/a/b/pull/2");
});

test("PR_URL_RE exposes the regex used by the form", () => {
  assert.ok(PR_URL_RE instanceof RegExp);
  assert.ok(PR_URL_RE.test("https://github.com/a/b/pull/1"));
  assert.ok(!PR_URL_RE.test("https://gitlab.com/a/b/pull/1"));
});
