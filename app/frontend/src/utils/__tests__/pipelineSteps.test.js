// Tests for pipeline step formatting.
//
// The backend response includes a `pipeline_steps` array:
//   [{ key, title, status: "done"|"cached"|"skipped"|"error", duration_ms, summary, details }]
// and a `timings_ms` object keyed by step name. The PipelineBreakdown card
// shows both — these helpers turn the raw payload into UI-friendly rows.

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  PIPELINE_STEP_KEYS,
  buildPipelineRows,
  formatDuration,
  cacheBadgeLabel,
} from "../pipelineSteps.js";

test("PIPELINE_STEP_KEYS lists the seven known step keys in display order", () => {
  assert.deepEqual(PIPELINE_STEP_KEYS, [
    "fetch_pr",
    "download_repo",
    "parse_functions",
    "embed_functions",
    "embed_query",
    "rank",
    "ground_truth",
  ]);
});

test("formatDuration converts milliseconds to a short human string", () => {
  assert.equal(formatDuration(0), "0 ms");
  assert.equal(formatDuration(1), "1 ms");
  assert.equal(formatDuration(999), "999 ms");
  assert.equal(formatDuration(1000), "1.0 s");
  assert.equal(formatDuration(1234), "1.2 s");
  assert.equal(formatDuration(60_000), "1:00.0");
  assert.equal(formatDuration(75_500), "1:15.5");
});

test("formatDuration tolerates null/undefined/non-numbers by returning '—'", () => {
  assert.equal(formatDuration(null), "—");
  assert.equal(formatDuration(undefined), "—");
  assert.equal(formatDuration("1"), "—");
  assert.equal(formatDuration(NaN), "—");
});

test("cacheBadgeLabel turns the cached booleans into readable chip text", () => {
  assert.equal(cacheBadgeLabel({ functions_cached: true, embeddings_cached: false }), "Functions cached");
  assert.equal(cacheBadgeLabel({ functions_cached: false, embeddings_cached: true }), "Embeddings cached");
  assert.equal(cacheBadgeLabel({ functions_cached: true, embeddings_cached: true }), "Both cached");
  assert.equal(cacheBadgeLabel({ functions_cached: false, embeddings_cached: false }), "Cold start");
  assert.equal(cacheBadgeLabel(undefined), "Cold start");
});

test("buildPipelineRows produces a row for every known step key in display order", () => {
  const rows = buildPipelineRows({
    pipeline_steps: [
      { key: "fetch_pr", status: "done", duration_ms: 320, summary: "Read PR #6767", details: null },
      { key: "rank", status: "done", duration_ms: 5, summary: "Ranked top 10", details: null },
    ],
    timings_ms: { fetch_pr: 320, rank: 5 },
  });
  assert.equal(rows.length, PIPELINE_STEP_KEYS.length);
  // First row corresponds to fetch_pr (from pipeline_steps)
  assert.equal(rows[0].key, "fetch_pr");
  assert.equal(rows[0].status, "done");
  assert.equal(rows[0].duration_ms, 320);
  assert.equal(rows[0].duration, "320 ms");
  assert.equal(rows[0].summary, "Read PR #6767");
  // Steps not in pipeline_steps fall back to timings_ms values with status 'cached' or 'done'
  assert.equal(rows[PIPELINE_STEP_KEYS.indexOf("download_repo")].duration_ms, undefined);
  // The rank row has the same key as fetch_pr status="done"
  assert.equal(rows.find((r) => r.key === "rank").summary, "Ranked top 10");
});

test("buildPipelineRows marks steps that appear in timings_ms but not pipeline_steps as 'cached' (or 'done')", () => {
  const rows = buildPipelineRows({
    pipeline_steps: [],
    timings_ms: { parse_functions: 12, embed_functions: 9 },
    cache: { functions_cached: true, embeddings_cached: true },
  });
  const parse = rows.find((r) => r.key === "parse_functions");
  const embed = rows.find((r) => r.key === "embed_functions");
  // parse_functions: cached (whole repo list came from cache)
  assert.equal(parse.status, "cached");
  assert.equal(parse.duration_ms, 12);
  assert.equal(parse.duration, "12 ms");
  // embed_functions: cached (embeddings cached too)
  assert.equal(embed.status, "cached");
  assert.equal(embed.duration_ms, 9);
});

test("buildPipelineRows merges timings_ms duration into steps that have it set to 0 or null", () => {
  const rows = buildPipelineRows({
    pipeline_steps: [{ key: "fetch_pr", status: "done", duration_ms: 0, summary: "ok", details: null }],
    timings_ms: { fetch_pr: 450 },
  });
  const r = rows.find((row) => row.key === "fetch_pr");
  assert.equal(r.duration_ms, 450);
  assert.equal(r.duration, "450 ms");
});

test("buildPipelineRows is robust to missing payloads", () => {
  const rows = buildPipelineRows({});
  assert.equal(rows.length, PIPELINE_STEP_KEYS.length);
  for (const r of rows) {
    assert.equal(typeof r.key, "string");
    assert.equal(typeof r.status, "string");
    assert.equal(typeof r.duration, "string");
    assert.equal(typeof r.summary, "string");
  }
});

test("buildPipelineRows passes through 'skipped' status from pipeline_steps", () => {
  const rows = buildPipelineRows({
    pipeline_steps: [
      { key: "ground_truth", status: "skipped", duration_ms: 0, summary: "PR not merged", details: null },
    ],
    timings_ms: {},
  });
  const r = rows.find((row) => row.key === "ground_truth");
  assert.equal(r.status, "skipped");
  assert.equal(r.summary, "PR not merged");
});

test("buildPipelineRows passes through 'error' status from pipeline_steps", () => {
  const rows = buildPipelineRows({
    pipeline_steps: [
      { key: "download_repo", status: "error", duration_ms: 1200, summary: "Repo too large", details: null },
    ],
    timings_ms: {},
  });
  const r = rows.find((row) => row.key === "download_repo");
  assert.equal(r.status, "error");
  assert.equal(r.summary, "Repo too large");
});
