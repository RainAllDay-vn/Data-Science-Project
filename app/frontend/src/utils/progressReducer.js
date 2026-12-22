// SSE progress reducer.
//
// Each `event` coming from /api/progress/{request_id} has the shape
//   { stage, status, message, percent, detail, elapsed_ms }.
// The reducer turns a stream of these into a single state object the
// ProgressChecklist can render (one entry per stage, with its own status
// icon, message, percent and elapsed time).
//
// Pure: no React, no DOM, no Date.now. Easy to unit-test.

// Single source of truth for the step keys lives in pipelineSteps.js
// (PIPELINE_STEP_KEYS / PIPELINE_STEP_TITLES); STAGES is the same list.
import { PIPELINE_STEP_KEYS } from "./pipelineSteps.js";

export const STAGES = PIPELINE_STEP_KEYS;

export const TERMINAL_STAGES = new Set(["done", "error"]);

const TERMINAL_STATUSES = new Set(["done", "skipped", "error", "cached"]);

/**
 * Build an empty progress state object. Every step is "pending" until an
 * event for it arrives.
 *
 * @returns {{
 *   steps: Record<string, {status:string,message:string,percent:number|null,elapsed_ms:number,detail:any}>,
 *   done: boolean,
 *   error: string|null,
 * }}
 */
export function initialProgressState() {
  const steps = {};
  for (const stage of STAGES) {
    steps[stage] = {
      status: "pending",
      message: "",
      percent: null,
      elapsed_ms: 0,
      detail: null,
    };
  }
  return { steps, done: false, error: null };
}

/**
 * Apply one SSE event to the state and return a new state object.
 * Unknown stages are ignored. Malformed events are no-ops.
 *
 * @param {ReturnType<typeof initialProgressState>} state
 * @param {any} event
 * @returns {ReturnType<typeof initialProgressState>}
 */
export function reduceProgressEvent(state, event) {
  if (!event || typeof event !== "object") return state;
  const { stage, status, message, percent, detail, elapsed_ms } = event;
  if (typeof stage !== "string") return state;

  // Terminal event for the whole pipeline (no per-step state change for it).
  if (stage === "done") {
    return { ...state, done: true };
  }
  if (stage === "error") {
    const msg = typeof message === "string" && message ? message : "Pipeline failed";
    return { ...state, error: msg, done: false };
  }
  // Ignore events for unknown stages
  if (!STAGES.includes(stage)) return state;

  // A non-terminal stage reporting an error also sets the top-level error,
  // so the UI can show "Pipeline failed" even before the terminal 'error' event.
  if (status === "error") {
    const msg = typeof message === "string" && message ? message : "Pipeline failed";
    const next = { ...state, steps: { ...state.steps }, error: msg };
    const prev = state.steps[stage];
    next.steps[stage] = {
      status: "error",
      message: typeof message === "string" ? message : "",
      percent: null,
      elapsed_ms:
        typeof elapsed_ms === "number" && Number.isFinite(elapsed_ms)
          ? elapsed_ms
          : prev?.elapsed_ms ?? 0,
      detail: detail ?? prev?.detail ?? null,
    };
    return next;
  }

  const next = { ...state, steps: { ...state.steps } };
  const prev = state.steps[stage] ?? {
    status: "pending",
    message: "",
    percent: null,
    elapsed_ms: 0,
    detail: null,
  };
  next.steps[stage] = {
    status: typeof status === "string" ? status : prev.status,
    message: typeof message === "string" ? message : prev.message,
    // percent is meaningful only when provided as a finite number
    percent:
      typeof percent === "number" && Number.isFinite(percent)
        ? Math.max(0, Math.min(100, percent))
        : null,
    elapsed_ms:
      typeof elapsed_ms === "number" && Number.isFinite(elapsed_ms) ? elapsed_ms : prev.elapsed_ms,
    detail: detail ?? prev.detail,
  };
  return next;
}

/**
 * Helper used by the ProgressChecklist to read a step's current status in
 * a way that is robust to future stages being added/removed.
 *
 * @param {Record<string, {status:string}>} steps
 * @param {string} stage
 * @returns {string}
 */
export function stageStatusFromEntries(steps, stage) {
  return steps[stage]?.status ?? "pending";
}

/**
 * Has the pipeline finished (terminal "done" event observed)? Convenience helper.
 *
 * @param {ReturnType<typeof initialProgressState>} state
 * @returns {boolean}
 */
export function isTerminal(state) {
  return Boolean(state.done || state.error);
}

/**
 * Reflect the final POST response into the progress state, preserving each
 * step's true status (`done`/`cached`/`skipped`/`error`) and `duration_ms`.
 *
 * Prefers `pipeline_steps` (authoritative per-step status) and falls back to
 * `timings_ms` (only when `pipeline_steps` is missing) — emitting a `done`
 * status for each timed stage, matching the legacy behaviour.
 *
 * Always ends by emitting the terminal `done` event so `state.done` flips
 * true and the loading checklist is hidden.
 *
 * Pure: returns a new state object without mutating the input.
 *
 * @param {ReturnType<typeof initialProgressState>} state
 * @param {Array<{key:string,status?:string,duration_ms?:number,summary?:string,details?:any}>|null|undefined} pipelineSteps
 * @param {Record<string,number>|null|undefined} timingsMs
 * @returns {ReturnType<typeof initialProgressState>}
 */
export function reflectFinalProgress(state, pipelineSteps, timingsMs) {
  const steps = Array.isArray(pipelineSteps) ? pipelineSteps : null;
  let next = state;
  if (steps && steps.length > 0) {
    for (const s of steps) {
      if (!s || typeof s.key !== "string") continue;
      next = reduceProgressEvent(next, {
        stage: s.key,
        status: typeof s.status === "string" ? s.status : "done",
        message: typeof s.summary === "string" ? s.summary : "",
        percent: null,
        detail: s.details ?? null,
        elapsed_ms:
          typeof s.duration_ms === "number" && Number.isFinite(s.duration_ms)
            ? s.duration_ms
            : null,
      });
    }
  } else if (timingsMs && typeof timingsMs === "object") {
    for (const [stage, ms] of Object.entries(timingsMs)) {
      if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) continue;
      next = reduceProgressEvent(next, {
        stage,
        status: "done",
        message: "",
        percent: null,
        detail: null,
        elapsed_ms: ms,
      });
    }
  }
  const totalMs =
    timingsMs && typeof timingsMs.total === "number" && Number.isFinite(timingsMs.total)
      ? timingsMs.total
      : 0;
  next = reduceProgressEvent(next, {
    stage: "done",
    status: "done",
    message: "",
    percent: null,
    detail: null,
    elapsed_ms: totalMs,
  });
  return next;
}

export { TERMINAL_STATUSES };
