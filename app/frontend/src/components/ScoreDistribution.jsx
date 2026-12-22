import {
  computeHistogramTicks,
  formatPercentile,
  resolveScoreDistribution,
  SCORE_BAR_LEGEND,
} from "../utils/scoreDistribution.js";

/**
 * Inline-SVG histogram of cosine-similarity scores plus a row of summary
 * stats and the legend. Falls back to a muted message when no scores exist.
 *
 * When the backend provides a `score_distribution` (computed over ALL N
 * candidates), we use that; otherwise we recompute from the top-k `functions`
 * we have on hand. The caption makes it clear which one is in use.
 *
 * @param {object} props
 * @param {Array<{rank:number, score?:number}>} props.functions
 * @param {object|null} [props.serverDist]  Raw `response.score_distribution`.
 */
export default function ScoreDistribution({ functions, serverDist }) {
  const resolved = resolveScoreDistribution(serverDist, functions, 12);
  const hist = resolved.histogram;
  const summary = resolved;
  const gap = resolved.top1_minus_top2_gap ?? 0;

  if (resolved.count === 0 || hist.length === 0) {
    return (
      <section className="card score-card" aria-labelledby="score-title">
        <div className="score-head">
          <h2 id="score-title" className="section-title">
            Score distribution
          </h2>
        </div>
        <p className="score-empty">No scores available yet.</p>
      </section>
    );
  }

  // SVG geometry
  const width = 520;
  const height = 140;
  const padX = 8;
  const padTop = 10;
  const padBottom = 24;
  const barAreaW = width - padX * 2;
  const barAreaH = height - padTop - padBottom;
  const maxCount = Math.max(1, ...hist.map((b) => b.count));
  // Each bucket gets a `slot`-wide column; the bar inside it is 2px narrower,
  // leaving a 2px gap between bars. computeHistogramTicks places tick labels
  // on the same slot grid (interior ticks sit on the gap midpoints), so the
  // two must stay in sync.
  const slot = hist.length > 0 ? barAreaW / hist.length : 0;
  const barWidth = slot - 2;

  // X-axis ticks on the bin edges; empty when every bucket is collapsed
  // (start === end) — that case renders a single centred label instead.
  const ticks = computeHistogramTicks(hist, { width, padX });
  const caption =
    resolved.source === "server"
      ? `across all ${resolved.count} candidates`
      : `across the ${resolved.count} candidates shown`;

  return (
    <section className="card score-card" aria-labelledby="score-title">
      <div className="score-head">
        <h2 id="score-title" className="section-title">
          Score distribution
        </h2>
        <span className="muted small">{caption}</span>
      </div>

      <div className="score-svg-wrap">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          width="100%"
          role="img"
          aria-label={`Histogram of ${resolved.count} similarity scores`}
        >
          {/* axes */}
          <line
            x1={padX}
            x2={width - padX}
            y1={height - padBottom}
            y2={height - padBottom}
            stroke="currentColor"
            strokeOpacity="0.15"
          />
          {hist.map((b, i) => {
            const h = maxCount > 0 ? (b.count / maxCount) * barAreaH : 0;
            const x = padX + i * slot;
            const y = height - padBottom - h;
            const fill = b.contains_top_k ? "var(--accent)" : "var(--border-strong)";
            return (
              <rect
                key={i}
                x={x}
                y={y}
                width={Math.max(barWidth, 2)}
                height={Math.max(h, b.count > 0 ? 2 : 0)}
                rx={2}
                fill={fill}
              />
            );
          })}
          {ticks.map((t, i) => (
            <text
              key={`tick-${i}`}
              x={t.x}
              y={height - padBottom + 12}
              textAnchor={t.textAnchor}
              fontSize="9"
              fill="currentColor"
              opacity="0.6"
            >
              {t.label}
            </text>
          ))}
        </svg>
      </div>

      <div className="score-stats">
        <span>
          min<strong>{formatPercentile(summary?.min)}</strong>
        </span>
        <span>
          median<strong>{formatPercentile(summary?.median)}</strong>
        </span>
        <span>
          mean<strong>{formatPercentile(summary?.mean)}</strong>
        </span>
        <span>
          p95<strong>{formatPercentile(summary?.p95)}</strong>
        </span>
        <span>
          max<strong>{formatPercentile(summary?.max)}</strong>
        </span>
        <span title="Score difference between the top match and the runner-up. Bigger = clearer winner.">
          Top-1 → Top-2 gap
          <strong>{typeof gap === "number" ? gap.toFixed(3) : "N/A"}</strong>
        </span>
      </div>

      <p className="score-legend">{SCORE_BAR_LEGEND}</p>
    </section>
  );
}
