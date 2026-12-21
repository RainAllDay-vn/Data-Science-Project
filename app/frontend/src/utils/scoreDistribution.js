// Score-distribution helpers.
//
// The backend may send a `score_distribution` object with histogram buckets
// already computed, plus summary stats (min/median/mean/p95/max,
// top1-top2 gap). When it doesn't, we compute one from the candidate scores
// we have (typically only the top_k we asked for, but that's still useful
// to show the shape of the distribution).

/**
 * Score-distribution summary stats. `null` is used as a sentinel for "no data"
 * so the UI can show "N/A" instead of crashing on NaN.
 *
 * @typedef {Object} ScoreSummary
 * @property {number} count
 * @property {number} min
 * @property {number} max
 * @property {number} mean
 * @property {number} std
 * @property {number} median
 * @property {number} p25
 * @property {number} p75
 * @property {number} p95
 */

/**
 * Build an SVG-friendly histogram from a list of similarity scores.
 *
 * Buckets are equal-width within [min..max] (or [0..1] when min >= 0). Each
 * bucket has {start, end, count, contains_top_k}. Buckets with `contains_top_k`
 * are rendered differently by the ScoreDistribution card so the user can see
 * where the Top-K results actually live.
 *
 * @param {number[]} scores
 * @param {number} bucketCount  how many buckets to divide the range into
 * @param {{topScores?:number[]}} [opts]
 * @returns {Array<{start:number,end:number,count:number,contains_top_k:boolean}>}
 */
export function computeHistogram(scores, bucketCount, opts = {}) {
  const valid = (scores ?? []).filter((s) => typeof s === "number" && Number.isFinite(s));
  if (valid.length === 0) return [];
  const topScores = (opts.topScores ?? []).filter((s) => typeof s === "number" && Number.isFinite(s));

  const min = Math.min(...valid, ...topScores);
  const max = Math.max(...valid, ...topScores);
  const lo = Math.min(0, min);
  const hi = Math.max(1, max);
  const range = hi - lo;
  const n = Math.max(1, bucketCount | 0);
  const width = range / n;

  const buckets = Array.from({ length: n }, (_, i) => ({
    start: +(lo + i * width).toFixed(6),
    end: +(lo + (i + 1) * width).toFixed(6),
    count: 0,
    contains_top_k: false,
  }));

  for (const s of valid) {
    let idx = Math.floor((s - lo) / width);
    if (idx >= n) idx = n - 1;
    if (idx < 0) idx = 0;
    buckets[idx].count++;
  }
  for (const s of topScores) {
    let idx = Math.floor((s - lo) / width);
    if (idx >= n) idx = n - 1;
    if (idx < 0) idx = 0;
    buckets[idx].contains_top_k = true;
  }
  return buckets;
}

/**
 * Compute summary stats for a list of similarity scores.
 *
 * @param {number[]} scores
 * @returns {ScoreSummary|null}
 */
export function computeSummary(scores) {
  const valid = (scores ?? []).filter((s) => typeof s === "number" && Number.isFinite(s));
  if (valid.length === 0) return null;
  const sorted = [...valid].sort((a, b) => a - b);
  const n = sorted.length;
  const sum = sorted.reduce((s, v) => s + v, 0);
  const mean = sum / n;
  const variance = sorted.reduce((s, v) => s + (v - mean) ** 2, 0) / n;
  return {
    count: n,
    min: sorted[0],
    max: sorted[n - 1],
    mean,
    std: Math.sqrt(variance),
    median: pick(sorted, 0.5),
    p25: pick(sorted, 0.25),
    p75: pick(sorted, 0.75),
    p95: pick(sorted, 0.95),
  };
}

/** Linear-interpolated percentile (matches numpy default). */
function pick(sortedAsc, p) {
  if (sortedAsc.length === 1) return sortedAsc[0];
  const rank = p * (sortedAsc.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  if (lo === hi) return sortedAsc[lo];
  const frac = rank - lo;
  return sortedAsc[lo] + (sortedAsc[hi] - sortedAsc[lo]) * frac;
}

/**
 * Gap between the top score and the next one. Positive means the best match
 * stands out from the runner-up; 0 means there is no second match yet.
 *
 * @param {number[]} scores
 * @returns {number}
 */
export function topOneVsTwoGap(scores) {
  const valid = (scores ?? []).filter((s) => typeof s === "number" && Number.isFinite(s));
  if (valid.length === 0) return 0;
  const sorted = [...valid].sort((a, b) => b - a);
  if (sorted.length < 2) return 0;
  return sorted[0] - sorted[1];
}

/**
 * Format a percentile / score for display in the UI.
 *
 * @param {number|null|undefined} v
 * @returns {string}
 */
export function formatPercentile(v) {
  if (v == null || !Number.isFinite(v)) return "N/A";
  return v.toFixed(3);
}

/**
 * Legend string shown under the histogram so users don't read bar height as raw similarity.
 * Single concise sentence — the highlighted-bucket note lives here too so we don't repeat it.
 */
export const SCORE_BAR_LEGEND =
  "Bar height = how many candidates landed in that similarity range. Bigger bar = more candidates; highlighted buckets contain the Top-K.";

/**
 * Format a histogram x-axis tick value, normalizing negative zero: bucket
 * boundaries near 0 can round to "-0.00", which reads as a bug. Returns
 * `null` for non-finite / nullish input so callers can skip the tick.
 *
 * @param {number|string|null|undefined} value
 * @param {number} [digits=2]
 * @returns {string|null}
 */
export function formatTick(value, digits = 2) {
  if (value == null) return null;
  const n = Number(value);
  if (!Number.isFinite(n)) return null;
  const rounded = Number(n.toFixed(digits));
  return (Object.is(rounded, -0) ? 0 : rounded).toFixed(digits);
}

/**
 * Compute the x-axis tick layout for the ScoreDistribution histogram.
 *
 * Labels sit on BIN EDGES (what histograms actually show), not bar centres:
 *
 *   - first edge (hist[0].start): left-aligned at `padX`
 *   - interior edges (hist[i].start): centred on the boundary between bar
 *     i-1 and bar i. Bars are laid out as x_i = padX + i*slot with a 2px
 *     gap, so the visual boundary is the gap midpoint padX + i*slot - 1.
 *   - last edge (hist[n-1].end): right-aligned at `width - padX`
 *
 * When every bucket is collapsed (start === end, e.g. one identical score
 * repeated) a single centred label is returned instead of the same number
 * repeated per edge. Interior edges are thinned (stride grows until
 * stride*slot >= minSpacing) so 2-decimal labels never overlap when there
 * are many narrow buckets; the first and last edges always render.
 *
 * @param {Array<{start:number,end:number}>|null|undefined} hist
 * @param {{width?:number,padX?:number,minSpacing?:number}} [geom]
 *   Geometry matching ScoreDistribution.jsx (defaults 520 / 8 / 32).
 * @returns {Array<{label:string,x:number,textAnchor:"start"|"middle"|"end"}>}
 */
export function computeHistogramTicks(hist, { width = 520, padX = 8, minSpacing = 32 } = {}) {
  if (!Array.isArray(hist) || hist.length === 0) return [];
  const n = hist.length;

  if (hist.every((b) => Number(b?.start) === Number(b?.end))) {
    const label = formatTick(hist[0]?.start);
    return label == null ? [] : [{ label, x: width / 2, textAnchor: "middle" }];
  }

  // Must match the bar layout in ScoreDistribution.jsx: bar i spans
  // [padX + i*slot, padX + i*slot + slot - 2].
  const slot = (width - padX * 2) / n;
  const stride = Math.max(1, Math.ceil(minSpacing / slot));

  const ticks = [];
  const first = formatTick(hist[0]?.start);
  if (first != null) ticks.push({ label: first, x: padX, textAnchor: "start" });
  for (let i = stride; i <= n - stride; i += stride) {
    const label = formatTick(hist[i]?.start);
    if (label != null) ticks.push({ label, x: padX + i * slot - 1, textAnchor: "middle" });
  }
  const last = formatTick(hist[n - 1]?.end);
  if (last != null) ticks.push({ label: last, x: width - padX, textAnchor: "end" });
  return ticks;
}

/**
 * Format the rightmost x-axis tick label from the last bucket's `end` value
 * (e.g. `"0.49"` when the highest bucket ends at 0.49). Returning `null` when
 * the histogram is empty lets the caller skip the tick entirely instead of
 * printing "NaN".
 *
 * @param {Array<{start:number,end:number}>|null|undefined} hist
 * @returns {string|null}
 */
export function lastBucketLabel(hist) {
  if (!Array.isArray(hist) || hist.length === 0) return null;
  const last = hist[hist.length - 1];
  return formatTick(last?.end);
}

/**
 * @typedef {Object} ResolvedScoreDistribution
 * @property {"server"|"client"} source  Where the data came from.
 * @property {Array<{start:number,end:number,count:number,contains_top_k:boolean}>} histogram
 * @property {number|null} count
 * @property {number|null} min
 * @property {number|null} max
 * @property {number|null} mean
 * @property {number|null} std
 * @property {number|null} median
 * @property {number|null} p25
 * @property {number|null} p75
 * @property {number|null} p95
 * @property {number|null} top1_minus_top2_gap
 */

/**
 * Pick a usable score distribution: prefer the server-provided histogram
 * (computed over ALL N candidates) and fall back to client-side computation
 * from the candidate scores we have on hand (typically only the top-k we
 * asked for, which is fine for showing the shape of the distribution).
 *
 * Returns null stats and an empty histogram when there is genuinely no data,
 * so the UI can render the empty state instead of crashing on NaN.
 *
 * @param {object|null|undefined} serverDist  Raw `score_distribution` from the response.
 * @param {Array<{score?:number}>|null|undefined} functions  Candidates we have scores for.
 * @param {number} [bins=12]  Bucket count for the client-side fallback.
 * @returns {ResolvedScoreDistribution}
 */
export function resolveScoreDistribution(serverDist, functions, bins = 12) {
  if (isUsableServerDist(serverDist)) {
    return {
      source: "server",
      histogram: serverDist.histogram.map((b) => ({
        start: Number(b.start),
        end: Number(b.end),
        count: Number(b.count) || 0,
        contains_top_k: Boolean(b.contains_top_k),
      })),
      count: numOrNull(serverDist.count),
      min: numOrNull(serverDist.min),
      max: numOrNull(serverDist.max),
      mean: numOrNull(serverDist.mean),
      std: numOrNull(serverDist.std),
      median: numOrNull(serverDist.median),
      p25: numOrNull(serverDist.p25),
      p75: numOrNull(serverDist.p75),
      p95: numOrNull(serverDist.p95),
      top1_minus_top2_gap: numOrNull(serverDist.top1_minus_top2_gap),
    };
  }

  const scores = (functions ?? [])
    .map((f) => (typeof f?.score === "number" && Number.isFinite(f.score) ? f.score : null))
    .filter((s) => s !== null);
  const summary = computeSummary(scores);
  const histogram = computeHistogram(scores, bins, { topScores: scores.slice(0, bins) });
  if (!summary) {
    return {
      source: "client",
      histogram: [],
      count: 0,
      min: null,
      max: null,
      mean: null,
      std: null,
      median: null,
      p25: null,
      p75: null,
      p95: null,
      top1_minus_top2_gap: null,
    };
  }
  return {
    source: "client",
    histogram,
    count: summary.count,
    min: summary.min,
    max: summary.max,
    mean: summary.mean,
    std: summary.std,
    median: summary.median,
    p25: summary.p25,
    p75: summary.p75,
    p95: summary.p95,
    top1_minus_top2_gap: topOneVsTwoGap(scores),
  };
}

function isUsableServerDist(serverDist) {
  if (!serverDist || typeof serverDist !== "object") return false;
  if (!Array.isArray(serverDist.histogram) || serverDist.histogram.length === 0) return false;
  // Need basic stats for the summary row to render anything meaningful.
  const hasStats =
    typeof serverDist.count === "number" &&
    typeof serverDist.min === "number" &&
    typeof serverDist.max === "number";
  return hasStats;
}

function numOrNull(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}
