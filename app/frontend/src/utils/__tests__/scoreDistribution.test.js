// Tests for the score-distribution helpers.
//
// The backend may send a `score_distribution` with histogram buckets already
// computed, plus summary stats (min/median/mean/p95/max, top1-top2 gap).
// When the backend does not send one, we compute it ourselves from the
// candidate scores (which are normally only available for the top_k we asked
// for, so we just visualise what we have).

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  computeHistogram,
  computeHistogramTicks,
  computeSummary,
  topOneVsTwoGap,
  formatPercentile,
  formatTick,
  SCORE_BAR_LEGEND,
  lastBucketLabel,
  resolveScoreDistribution,
} from "../scoreDistribution.js";

// Must match the SVG geometry in ScoreDistribution.jsx (width / padX).
const TICK_GEOM = { width: 520, padX: 8 };

// ---------- histogram ----------

test("computeHistogram divides scores into N equal-width buckets sorted by 'start'", () => {
  const scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
  const hist = computeHistogram(scores, 5);
  assert.equal(hist.length, 5);
  // buckets sorted by start
  for (let i = 1; i < hist.length; i++) {
    assert.ok(hist[i].start >= hist[i - 1].start);
  }
  // total count equals input length
  const total = hist.reduce((s, b) => s + b.count, 0);
  assert.equal(total, scores.length);
});

test("computeHistogram marks buckets that contain the top_k scores with contains_top_k=true", () => {
  // Pass topScores as a separate list so the bucket can be flagged.
  const scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95];
  const topScores = [0.95, 0.9, 0.8];
  const hist = computeHistogram(scores, 5, { topScores });
  const flagged = hist.filter((b) => b.contains_top_k);
  assert.ok(flagged.length >= 1, "at least one bucket should be flagged");
  for (const b of flagged) {
    // every flagged bucket has at least one top score in its [start, end)
    assert.ok(topScores.some((s) => s >= b.start && s < b.end || (b.end === 1 && s === b.end)));
  }
});

test("computeHistogram handles a single score by placing it in one bucket", () => {
  const hist = computeHistogram([0.42], 5);
  const total = hist.reduce((s, b) => s + b.count, 0);
  assert.equal(total, 1);
  assert.equal(hist.some((b) => b.count === 1), true);
});

test("computeHistogram returns an empty array for empty scores", () => {
  assert.deepEqual(computeHistogram([], 5), []);
});

// ---------- summary stats ----------

test("computeSummary returns min/median/mean/p95/max for a numeric array", () => {
  const out = computeSummary([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
  assert.equal(out.min, 0.1);
  assert.equal(out.max, 1.0);
  // Use approximate equality: percentiles are linear-interpolated and pick up
  // floating-point noise (e.g. 0.55 → 0.55000000000000004).
  assert.ok(Math.abs(out.median - 0.55) < 1e-9, `median ${out.median}`);
  assert.ok(Math.abs(out.p95 - 0.955) < 1e-9, `p95 ${out.p95}`);
  assert.ok(Math.abs(out.mean - 0.55) < 1e-9);
});

test("computeSummary returns null for empty arrays (so the UI can show 'N/A')", () => {
  assert.equal(computeSummary([]), null);
});

test("computeSummary tolerates a single score", () => {
  const out = computeSummary([0.42]);
  assert.equal(out.min, 0.42);
  assert.equal(out.max, 0.42);
  assert.equal(out.median, 0.42);
  assert.equal(out.mean, 0.42);
});

// ---------- top-1 vs top-2 gap ----------

test("topOneVsTwoGap is top-1 minus top-2 (NaN-safe)", () => {
  assert.ok(Math.abs(topOneVsTwoGap([0.9, 0.7, 0.5]) - 0.2) < 1e-9);
  assert.ok(Math.abs(topOneVsTwoGap([0.9, 0.85, 0.5]) - 0.05) < 1e-9);
  assert.equal(topOneVsTwoGap([0.5]), 0);
  assert.equal(topOneVsTwoGap([]), 0);
});

test("topOneVsTwoGap ignores non-finite numbers", () => {
  assert.ok(Math.abs(topOneVsTwoGap([0.9, Number.NaN, 0.5]) - 0.4) < 1e-9);
});

// ---------- formatting ----------

test("formatPercentile formats numbers with 3 decimals and 'N/A' for null/undefined", () => {
  assert.equal(formatPercentile(0.5), "0.500");
  assert.equal(formatPercentile(0.123456), "0.123");
  assert.equal(formatPercentile(null), "N/A");
  assert.equal(formatPercentile(undefined), "N/A");
});

test("SCORE_BAR_LEGEND is a short, present-tense string explaining the bars", () => {
  assert.equal(typeof SCORE_BAR_LEGEND, "string");
  assert.ok(SCORE_BAR_LEGEND.length > 0);
  // The histogram is a bar chart: explain bar HEIGHT (not "length"), and
  // already mention the highlighted Top-K buckets so we don't repeat it in
  // a second paragraph below the card.
  assert.match(SCORE_BAR_LEGEND, /bar height/i);
  assert.doesNotMatch(SCORE_BAR_LEGEND, /bar length/i);
  assert.match(SCORE_BAR_LEGEND, /top-?k/i);
});

test("lastBucketLabel returns the last bucket's end as a 2-decimal string", () => {
  // Empty / missing input → null (caller can fall back or skip)
  assert.equal(lastBucketLabel([]), null);
  assert.equal(lastBucketLabel(null), null);
  assert.equal(lastBucketLabel(undefined), null);
  // Single bucket
  assert.equal(lastBucketLabel([{ start: 0.4, end: 0.49 }]), "0.49");
  // Multi-bucket: only the LAST bucket's end matters (regression for the
  // old hardcoded "1.00" tick that broke when max < 1).
  assert.equal(
    lastBucketLabel([
      { start: 0, end: 0.1 },
      { start: 0.4, end: 0.491 },
    ]),
    "0.49"
  );
  // Buckets that span 0..1 still display "1.00".
  assert.equal(
    lastBucketLabel([
      { start: 0, end: 0.5 },
      { start: 0.5, end: 1 },
    ]),
    "1.00"
  );
});

test("lastBucketLabel returns null for malformed bucket entries", () => {
  assert.equal(lastBucketLabel([{ start: 0, end: "bad" }]), null);
  assert.equal(lastBucketLabel([{ start: 0, end: NaN }]), null);
});

// ---------- formatTick (negative-zero normalization) ----------

test("formatTick formats values with 2 decimals by default", () => {
  assert.equal(formatTick(0.456), "0.46");
  assert.equal(formatTick(1), "1.00");
  assert.equal(formatTick(0.5), "0.50");
});

test("formatTick normalizes negative zero ('-0.00') to '0.00'", () => {
  // Bucket boundaries near zero can round to -0.00 (e.g. lo = -0.001 edge
  // starts); ticks must never print "-0.00".
  assert.equal(formatTick(-0), "0.00");
  assert.equal(formatTick(-0.001), "0.00");
  assert.equal(formatTick(-0.004), "0.00");
  assert.equal(formatTick(-0.0000001), "0.00");
});

test("formatTick keeps genuinely negative values negative", () => {
  assert.equal(formatTick(-0.006), "-0.01");
  assert.equal(formatTick(-0.5), "-0.50");
});

test("formatTick honours the digits argument", () => {
  assert.equal(formatTick(0.456, 1), "0.5");
  assert.equal(formatTick(-0.0004, 1), "0.0");
});

test("formatTick returns null for non-finite / nullish input", () => {
  assert.equal(formatTick(null), null);
  assert.equal(formatTick(undefined), null);
  assert.equal(formatTick(Number.NaN), null);
  assert.equal(formatTick(Number.POSITIVE_INFINITY), null);
  assert.equal(formatTick("bad"), null);
});

// ---------- computeHistogramTicks (bin-edge x-axis layout) ----------

test("computeHistogramTicks returns [] for empty or malformed histograms", () => {
  assert.deepEqual(computeHistogramTicks([], TICK_GEOM), []);
  assert.deepEqual(computeHistogramTicks(null, TICK_GEOM), []);
  assert.deepEqual(computeHistogramTicks(undefined, TICK_GEOM), []);
  assert.deepEqual(computeHistogramTicks("nope", TICK_GEOM), []);
});

test("computeHistogramTicks places the first label left-aligned on the first bin edge", () => {
  const hist = [
    { start: 0, end: 0.5, count: 1, contains_top_k: false },
    { start: 0.5, end: 1, count: 1, contains_top_k: false },
  ];
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  assert.equal(ticks[0].label, "0.00");
  assert.equal(ticks[0].x, 8); // padX
  assert.equal(ticks[0].textAnchor, "start");
});

test("computeHistogramTicks centers interior labels on the boundary between adjacent bars", () => {
  // slot = (520 - 2*8) / 2 = 252; the visual boundary between bar 0 and bar 1
  // is the midpoint of the 2px inter-bar gap: padX + 1*slot - 1 = 259.
  const hist = [
    { start: 0, end: 0.5, count: 1, contains_top_k: false },
    { start: 0.5, end: 1, count: 1, contains_top_k: false },
  ];
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  assert.equal(ticks.length, 3);
  assert.equal(ticks[1].label, "0.50");
  assert.equal(ticks[1].x, 259);
  assert.equal(ticks[1].textAnchor, "middle");
});

test("computeHistogramTicks right-aligns the final label on the last bin edge", () => {
  const hist = [
    { start: 0, end: 0.5, count: 1, contains_top_k: false },
    { start: 0.5, end: 1, count: 1, contains_top_k: false },
  ];
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  assert.equal(ticks[ticks.length - 1].label, "1.00");
  assert.equal(ticks[ticks.length - 1].x, 512); // width - padX
  assert.equal(ticks[ticks.length - 1].textAnchor, "end");
});

test("computeHistogramTicks handles a single bucket with just two edge labels", () => {
  const hist = [{ start: 0.4, end: 0.49, count: 3, contains_top_k: false }];
  assert.deepEqual(computeHistogramTicks(hist, TICK_GEOM), [
    { label: "0.40", x: 8, textAnchor: "start" },
    { label: "0.49", x: 512, textAnchor: "end" },
  ]);
});

test("computeHistogramTicks shows one centered label when every bucket is collapsed", () => {
  // Every score identical → all buckets have start === end (server dists can
  // send this). Printing the same number on every edge is noise.
  const hist = [
    { start: 0.75, end: 0.75, count: 1, contains_top_k: true },
    { start: 0.75, end: 0.75, count: 1, contains_top_k: false },
  ];
  assert.deepEqual(computeHistogramTicks(hist, TICK_GEOM), [
    { label: "0.75", x: 260, textAnchor: "middle" },
  ]);
});

test("computeHistogramTicks keeps the last interior label clear of the final label (0.45/0.51 regression)", () => {
  // 12 buckets ending at 0.51. Under the old bar-centre labelling, the last
  // bucket's start ("0.45") was centred under the final bar (~x=490), which
  // collided with the right-aligned "0.51" at x=512.
  const hist = Array.from({ length: 12 }, (_, i) =>
    i < 11
      ? { start: i * 0.04090909090909091, end: (i + 1) * 0.04090909090909091, count: 1, contains_top_k: false }
      : { start: 0.45, end: 0.51, count: 2, contains_top_k: true }
  );
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  const last = ticks[ticks.length - 1];
  const secondLast = ticks[ticks.length - 2];
  assert.equal(secondLast.label, "0.45");
  assert.equal(secondLast.textAnchor, "middle");
  assert.equal(secondLast.x, 8 + 11 * 42 - 1); // centred on the last bin edge, not the bar centre
  assert.equal(last.label, "0.51");
  assert.equal(last.textAnchor, "end");
  assert.ok(last.x - secondLast.x >= 24, `gap ${last.x - secondLast.x}`);
});

test("computeHistogramTicks thins interior labels when buckets get too narrow to fit them", () => {
  // 40 buckets → slot ≈ 12.6px, narrower than a 2-decimal label (~20px at
  // font-size 9), so interior edges must be skipped. First/last always stay.
  const hist = Array.from({ length: 40 }, (_, i) => ({
    start: i / 40,
    end: (i + 1) / 40,
    count: 1,
    contains_top_k: false,
  }));
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  assert.equal(ticks[0].x, 8);
  assert.equal(ticks[ticks.length - 1].x, 512);
  assert.ok(ticks.length < 40, `expected thinning, got ${ticks.length} ticks`);
  for (let i = 1; i < ticks.length; i++) {
    assert.ok(ticks[i].x > ticks[i - 1].x, `x not increasing at ${i}`);
    assert.ok(ticks[i].x - ticks[i - 1].x >= 24, `gap ${ticks[i].x - ticks[i - 1].x} too small at ${i}`);
  }
});

test("computeHistogramTicks normalizes -0.00 edge labels to 0.00", () => {
  const hist = [
    { start: -0.001, end: 0.25, count: 1, contains_top_k: false },
    { start: 0.25, end: 0.5, count: 1, contains_top_k: false },
  ];
  const ticks = computeHistogramTicks(hist, TICK_GEOM);
  assert.equal(ticks[0].label, "0.00");
});

test("computeHistogramTicks skips ticks whose bucket bounds are not finite numbers", () => {
  const hist = [
    { start: "bad", end: 0.5, count: 1, contains_top_k: false },
    { start: 0.5, end: 1, count: 1, contains_top_k: false },
  ];
  assert.deepEqual(computeHistogramTicks(hist, TICK_GEOM), [
    { label: "0.50", x: 259, textAnchor: "middle" },
    { label: "1.00", x: 512, textAnchor: "end" },
  ]);
});

// ---------- resolveScoreDistribution (server vs client) ----------

test("resolveScoreDistribution prefers the server-provided histogram (source='server')", () => {
  const serverDist = {
    count: 100,
    min: 0.1,
    max: 0.95,
    mean: 0.5,
    std: 0.2,
    median: 0.5,
    p25: 0.3,
    p75: 0.7,
    p95: 0.9,
    top1_minus_top2_gap: 0.05,
    histogram: [
      { start: 0.1, end: 0.2, count: 10, contains_top_k: false },
      { start: 0.85, end: 0.95, count: 20, contains_top_k: true },
    ],
  };
  // Client functions are deliberately smaller / different so we can prove
  // the helper didn't fall back to recomputing.
  const fns = [{ score: 0.9 }, { score: 0.8 }];
  const out = resolveScoreDistribution(serverDist, fns, 12);
  assert.equal(out.source, "server");
  assert.equal(out.count, 100);
  assert.equal(out.min, 0.1);
  assert.equal(out.max, 0.95);
  assert.equal(out.mean, 0.5);
  assert.equal(out.top1_minus_top2_gap, 0.05);
  // Server histogram is passed through untouched
  assert.deepEqual(out.histogram, serverDist.histogram);
});

test("resolveScoreDistribution falls back to client-side computation when serverDist is missing", () => {
  const fns = [{ score: 0.9 }, { score: 0.8 }, { score: 0.5 }];
  const out = resolveScoreDistribution(undefined, fns, 12);
  assert.equal(out.source, "client");
  assert.equal(out.count, 3);
  assert.equal(out.min, 0.5);
  assert.equal(out.max, 0.9);
  assert.ok(Array.isArray(out.histogram));
  assert.ok(out.histogram.length > 0);
});

test("resolveScoreDistribution falls back when serverDist has an empty histogram", () => {
  const fns = [{ score: 0.9 }, { score: 0.8 }];
  const out = resolveScoreDistribution({ histogram: [] }, fns, 12);
  assert.equal(out.source, "client");
  assert.equal(out.count, 2);
  assert.ok(out.histogram.length > 0);
});

test("resolveScoreDistribution falls back when serverDist is missing required stats", () => {
  const fns = [{ score: 0.9 }, { score: 0.8 }];
  // histogram exists but no count / min / max -> not a usable server payload
  const partial = { histogram: [{ start: 0, end: 1, count: 1, contains_top_k: false }] };
  const out = resolveScoreDistribution(partial, fns, 12);
  assert.equal(out.source, "client");
  assert.equal(out.count, 2);
});

test("resolveScoreDistribution returns an empty client distribution when no scores are available", () => {
  const out = resolveScoreDistribution(undefined, [], 12);
  assert.equal(out.source, "client");
  assert.equal(out.count, 0);
  assert.deepEqual(out.histogram, []);
  // stats are null so the UI can show 'N/A'
  assert.equal(out.min, null);
  assert.equal(out.max, null);
});

test("resolveScoreDistribution handles a server histogram with a single bucket where start === end", () => {
  const serverDist = {
    count: 1,
    min: 0.75,
    max: 0.75,
    mean: 0.75,
    std: 0,
    median: 0.75,
    p25: 0.75,
    p75: 0.75,
    p95: 0.75,
    top1_minus_top2_gap: null,
    histogram: [{ start: 0.75, end: 0.75, count: 1, contains_top_k: true }],
  };
  const out = resolveScoreDistribution(serverDist, [], 12);
  assert.equal(out.source, "server");
  assert.equal(out.histogram.length, 1);
  assert.equal(out.histogram[0].start, 0.75);
  assert.equal(out.histogram[0].end, 0.75);
  assert.equal(out.histogram[0].count, 1);
  // top1_minus_top2_gap is preserved as null when the server reports it
  assert.equal(out.top1_minus_top2_gap, null);
});
