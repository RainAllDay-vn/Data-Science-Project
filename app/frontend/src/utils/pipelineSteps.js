// Pipeline-step formatting.
//
// The backend response includes a `pipeline_steps` array:
//   [{ key, title, status: "done"|"cached"|"skipped"|"error", duration_ms, summary, details }]
// and a `timings_ms` object keyed by step name. The PipelineBreakdown card
// shows both — these helpers turn the raw payload into UI-friendly rows.
//
// This module is the single source of truth for the 7 pipeline step keys and
// their human-readable titles; progressReducer.js (STAGES) and
// ProgressChecklist.jsx derive theirs from here.

// Human-readable titles for the seven pipeline steps, in display order.
export const PIPELINE_STEP_TITLES = {
  fetch_pr: "Fetch PR",
  download_repo: "Download snapshot",
  parse_functions: "Parse & filter",
  embed_functions: "Embed functions",
  embed_query: "Embed query",
  rank: "Score & rank",
  ground_truth: "Ground truth",
};

export const PIPELINE_STEP_KEYS = Object.keys(PIPELINE_STEP_TITLES);

// Cache attribution per step (used to label a step as "cached" when it appears
// in timings_ms but not in pipeline_steps).
const STEP_CACHE = {
  fetch_pr: "fetch",
  download_repo: "fetch",
  parse_functions: "functions",
  embed_functions: "embeddings",
  embed_query: "never", // query embedding is never cached
  rank: "never",        // ranking is a cheap CPU step; treat as instant
  ground_truth: "never",
};

/**
 * Format a duration in milliseconds as a short, human-friendly string.
 *
 * @param {number|null|undefined} ms
 * @returns {string}
 */
export function formatDuration(ms) {
  if (typeof ms !== "number" || !Number.isFinite(ms)) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  const total = Math.floor(ms / 1000);
  const m = Math.floor(total / 60);
  const s = total - m * 60;
  return `${m}:${String(s).padStart(2, "0")}.${Math.floor((ms % 1000) / 100)}`;
}

/**
 * Build the chip text for the cache split badges.
 *
 * @param {{functions_cached?:boolean, embeddings_cached?:boolean}|undefined} cache
 * @returns {string}
 */
export function cacheBadgeLabel(cache) {
  const f = Boolean(cache?.functions_cached);
  const e = Boolean(cache?.embeddings_cached);
  if (f && e) return "Both cached";
  if (f) return "Functions cached";
  if (e) return "Embeddings cached";
  return "Cold start";
}

/**
 * Decide the "cached" status for a step that has timings_ms but no explicit
 * pipeline_steps entry.
 *
 * @param {string} key
 * @param {{functions_cached?:boolean, embeddings_cached?:boolean}|undefined} cache
 * @returns {boolean}
 */
function stepIsCached(key, cache) {
  const kind = STEP_CACHE[key];
  if (kind === "functions") return Boolean(cache?.functions_cached);
  if (kind === "embeddings") return Boolean(cache?.embeddings_cached);
  return false;
}

/**
 * Build the rows the PipelineBreakdown card renders. One row per known step
 * key, in display order, each one carrying the most informative status /
 * duration / summary we have.
 *
 * @param {object} response  The full /api/functions response.
 * @returns {Array<{key:string,title:string,status:string,duration_ms:number|null,duration:string,summary:string,details:any}>}
 */
export function buildPipelineRows(response) {
  const pipelineSteps = Array.isArray(response?.pipeline_steps) ? response.pipeline_steps : [];
  const timings = response?.timings_ms && typeof response.timings_ms === "object" ? response.timings_ms : {};
  const cache = response?.cache;
  const byKey = new Map();
  for (const step of pipelineSteps) {
    if (step && typeof step.key === "string") byKey.set(step.key, step);
  }
  return PIPELINE_STEP_KEYS.map((key) => {
    const explicit = byKey.get(key);
    const timed = timings[key];
    if (explicit) {
      // Prefer explicit duration, fall back to timings_ms
      const duration_ms =
        typeof explicit.duration_ms === "number" && explicit.duration_ms > 0
          ? explicit.duration_ms
          : typeof timed === "number"
          ? timed
          : 0;
      return {
        key,
        title: explicit.title ?? titleFor(key),
        status: explicit.status ?? "done",
        duration_ms,
        duration: formatDuration(duration_ms),
        summary: typeof explicit.summary === "string" ? explicit.summary : "",
        details: explicit.details ?? null,
      };
    }
    if (typeof timed === "number") {
      const cached = stepIsCached(key, cache);
      return {
        key,
        title: titleFor(key),
        status: cached ? "cached" : "done",
        duration_ms: timed,
        duration: formatDuration(timed),
        summary: cached ? "Served from cache" : "Done",
        details: null,
      };
    }
    return {
      key,
      title: titleFor(key),
      status: "pending",
      duration_ms: undefined,
      duration: "—",
      summary: "",
      details: null,
    };
  });
}

function titleFor(key) {
  return PIPELINE_STEP_TITLES[key] ?? key;
}
