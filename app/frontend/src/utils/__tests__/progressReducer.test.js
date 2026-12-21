// Tests for the SSE progress reducer.
//
// Each `event` coming from /api/progress/{request_id} has the shape
//   { stage, status, message, percent, detail, elapsed_ms }.
// The reducer turns a stream of these into a single state object the
// ProgressChecklist can render (one entry per stage, with its own status
// icon, message, percent and elapsed time).

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  STAGES,
  initialProgressState,
  reduceProgressEvent,
  stageStatusFromEntries,
  reflectFinalProgress,
} from "../progressReducer.js";

test("STAGES lists the six user-facing pipeline steps in display order", () => {
  assert.deepEqual(STAGES, [
    "fetch_pr",
    "download_repo",
    "parse_functions",
    "embed_functions",
    "embed_query",
    "rank",
    "ground_truth",
  ]);
});

test("initialProgressState marks every stage as pending", () => {
  const state = initialProgressState();
  for (const s of STAGES) {
    assert.equal(state.steps[s].status, "pending");
    assert.equal(state.steps[s].message, "");
    assert.equal(state.steps[s].percent, null);
    assert.equal(state.steps[s].elapsed_ms, 0);
  }
  assert.equal(state.done, false);
  assert.equal(state.error, null);
});

test("a 'running' event marks the step as running with the given message", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "fetch_pr",
    status: "running",
    message: "Reading PR #6767…",
    percent: null,
    detail: null,
    elapsed_ms: 240,
  });
  assert.equal(state.steps.fetch_pr.status, "running");
  assert.equal(state.steps.fetch_pr.message, "Reading PR #6767…");
  assert.equal(state.steps.fetch_pr.elapsed_ms, 240);
  // Other stages remain pending.
  assert.equal(state.steps.download_repo.status, "pending");
});

test("a 'done' event marks the step as done (and keeps the message)", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "fetch_pr",
    status: "done",
    message: "Read PR #6767",
    percent: 100,
    detail: null,
    elapsed_ms: 320,
  });
  assert.equal(state.steps.fetch_pr.status, "done");
  assert.equal(state.steps.fetch_pr.message, "Read PR #6767");
  assert.equal(state.steps.fetch_pr.percent, 100);
});

test("a 'skipped' event marks the step as skipped with a 'skipped' status", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "ground_truth",
    status: "skipped",
    message: "PR is not merged",
    percent: null,
    detail: null,
    elapsed_ms: 5,
  });
  assert.equal(state.steps.ground_truth.status, "skipped");
  assert.equal(state.steps.ground_truth.message, "PR is not merged");
});

test("the 'done' terminal event flips state.done=true and keeps step states", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "rank",
    status: "done",
    message: "Ranked",
    percent: 100,
    detail: null,
    elapsed_ms: 1000,
  });
  state = reduceProgressEvent(state, {
    stage: "done",
    status: "done",
    message: "Pipeline complete",
    percent: 100,
    detail: null,
    elapsed_ms: 12345,
  });
  assert.equal(state.done, true);
  assert.equal(state.steps.rank.status, "done");
  // A later 'done' event for a previously-running step still updates that step.
  state = reduceProgressEvent(state, {
    stage: "rank",
    status: "done",
    message: "Ranked again (no-op)",
    percent: 100,
    detail: null,
    elapsed_ms: 1100,
  });
  assert.equal(state.done, true);
  assert.equal(state.steps.rank.message, "Ranked again (no-op)");
});

test("an 'error' event at any stage flips state.error and marks the step as error", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "download_repo",
    status: "error",
    message: "Repo is private",
    percent: null,
    detail: { status: 404 },
    elapsed_ms: 5000,
  });
  assert.equal(state.error, "Repo is private");
  assert.equal(state.steps.download_repo.status, "error");
  // The pipeline is not marked as 'done'.
  assert.equal(state.done, false);
});

test("an 'error' event on the terminal 'error' stage sets state.error from its message", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "error",
    status: "error",
    message: "Server crashed",
    percent: null,
    detail: null,
    elapsed_ms: 0,
  });
  assert.equal(state.error, "Server crashed");
});

test("percent is preserved only when provided (null stays null)", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "embed_functions",
    status: "running",
    message: "Encoding 320 / 1024",
    percent: 31,
    detail: null,
    elapsed_ms: 1000,
  });
  assert.equal(state.steps.embed_functions.percent, 31);
  state = reduceProgressEvent(state, {
    stage: "embed_functions",
    status: "running",
    message: "Encoding 600 / 1024",
    percent: null,
    detail: null,
    elapsed_ms: 2000,
  });
  assert.equal(state.steps.embed_functions.percent, null);
});

test("a 'cached' step (no SSE event for it directly) starts as pending unless later updated", () => {
  // The backend doesn't emit a 'cached' SSE event — cached steps are inferred
  // from the final response. The reducer just has to leave them 'pending' so
  // the UI can mark them cached once results arrive.
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "rank",
    status: "done",
    message: "Ranked",
    percent: 100,
    detail: null,
    elapsed_ms: 100,
  });
  assert.equal(state.steps.embed_functions.status, "pending");
  // And stageStatusFromEntries marks missing ones as 'pending'
  assert.equal(stageStatusFromEntries(state.steps, "embed_functions"), "pending");
});

test("unknown stages are ignored without crashing", () => {
  let state = initialProgressState();
  state = reduceProgressEvent(state, {
    stage: "mystery",
    status: "done",
    message: "?",
    percent: null,
    detail: null,
    elapsed_ms: 0,
  });
  // State should still be usable, no mystery entry created
  assert.equal(state.steps.mystery, undefined);
  assert.equal(state.steps.fetch_pr.status, "pending");
});

test("reduceProgressEvent tolerates a malformed event payload", () => {
  let state = initialProgressState();
  // Not an object -> no crash, no change
  state = reduceProgressEvent(state, null);
  state = reduceProgressEvent(state, "hello");
  assert.deepEqual(state, initialProgressState());
});

test("reduceProgressEvent is pure: it returns a new state object", () => {
  const a = initialProgressState();
  const b = reduceProgressEvent(a, {
    stage: "fetch_pr",
    status: "running",
    message: "Reading",
    percent: null,
    detail: null,
    elapsed_ms: 50,
  });
  assert.notEqual(a, b);
  assert.equal(a.steps.fetch_pr.status, "pending"); // a is unchanged
  assert.equal(b.steps.fetch_pr.status, "running");
});

// ---------- reflectFinalProgress (post-response reflection) ----------

test("reflectFinalProgress preserves 'cached' / 'skipped' / 'error' statuses from pipeline_steps", () => {
  let state = initialProgressState();
  const steps = [
    { key: "fetch_pr", status: "cached", duration_ms: 5, summary: "Served from cache" },
    { key: "download_repo", status: "done", duration_ms: 1200, summary: "Downloaded" },
    { key: "parse_functions", status: "cached", duration_ms: 8 },
    { key: "ground_truth", status: "skipped", duration_ms: 0, summary: "PR not merged" },
  ];
  state = reflectFinalProgress(state, steps, {});
  // Non-'done' statuses survive — the old code unconditionally emitted 'done'
  // and overwrote them.
  assert.equal(state.steps.fetch_pr.status, "cached");
  assert.equal(state.steps.fetch_pr.elapsed_ms, 5);
  assert.equal(state.steps.download_repo.status, "done");
  assert.equal(state.steps.download_repo.elapsed_ms, 1200);
  assert.equal(state.steps.parse_functions.status, "cached");
  assert.equal(state.steps.ground_truth.status, "skipped");
  // And the terminal 'done' event flips state.done=true.
  assert.equal(state.done, true);
});

test("reflectFinalProgress falls back to timings_ms when pipeline_steps is absent", () => {
  let state = initialProgressState();
  const timings = { fetch_pr: 320, download_repo: 4100, parse_functions: 12 };
  state = reflectFinalProgress(state, undefined, timings);
  // Each timed step gets status='done' (the old default behaviour).
  assert.equal(state.steps.fetch_pr.status, "done");
  assert.equal(state.steps.fetch_pr.elapsed_ms, 320);
  assert.equal(state.steps.download_repo.status, "done");
  assert.equal(state.steps.download_repo.elapsed_ms, 4100);
  assert.equal(state.steps.parse_functions.status, "done");
  // Steps absent from both pipeline_steps and timings_ms stay pending.
  assert.equal(state.steps.embed_functions.status, "pending");
  assert.equal(state.done, true);
});

test("reflectFinalProgress prefers pipeline_steps over timings_ms when both are present", () => {
  let state = initialProgressState();
  const steps = [
    { key: "fetch_pr", status: "skipped", duration_ms: 0, summary: "Already cached" },
  ];
  // timings_ms would normally report fetch_pr as 'done' — pipeline_steps wins.
  const timings = { fetch_pr: 9999 };
  state = reflectFinalProgress(state, steps, timings);
  assert.equal(state.steps.fetch_pr.status, "skipped");
  assert.equal(state.steps.fetch_pr.elapsed_ms, 0);
});

test("reflectFinalProgress is robust to missing or empty payloads", () => {
  let state = initialProgressState();
  // No pipeline_steps, no timings_ms — should just flip state.done and not crash.
  state = reflectFinalProgress(state, undefined, undefined);
  assert.equal(state.done, true);
  // All steps stay as they were.
  for (const s of STAGES) {
    assert.equal(state.steps[s].status, "pending");
  }
  // Empty arrays/objects are also fine.
  state = reflectFinalProgress(state, [], {});
  assert.equal(state.done, true);
});

test("reflectFinalProgress is pure: returns a new state object", () => {
  const a = initialProgressState();
  const b = reflectFinalProgress(a, [{ key: "fetch_pr", status: "done", duration_ms: 100 }], {});
  assert.notEqual(a, b);
  assert.equal(a.steps.fetch_pr.status, "pending");
  assert.equal(b.steps.fetch_pr.status, "done");
});
