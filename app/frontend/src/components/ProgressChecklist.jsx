import { useEffect, useState } from "react";
import { initialProgressState, reduceProgressEvent, STAGES } from "../utils/progressReducer.js";

// Human-readable titles for the six (well, seven) steps.
const STEP_TITLES = {
  fetch_pr: "Fetch PR",
  download_repo: "Download snapshot",
  parse_functions: "Parse & filter",
  embed_functions: "Embed functions",
  embed_query: "Embed query",
  rank: "Score & rank",
  ground_truth: "Ground truth",
};

function defaultStep() {
  return { status: "pending", message: "", percent: null, elapsed_ms: 0 };
}

function formatMs(ms) {
  if (!ms || ms < 1000) return `${ms || 0} ms`;
  return `${(ms / 1000).toFixed(1)} s`;
}

/**
 * The live progress checklist that replaces the old spinner card.
 *
 * @param {{
 *   steps: Record<string, {status:string,message:string,percent:number|null,elapsed_ms:number}>,
 *   done: boolean,
 *   error: string|null,
 *   onCancel?: () => void,
 * }} props
 */
export default function ProgressChecklist({ steps, done, error, onCancel }) {
  // Tick once per second so the "elapsed" counters keep moving while SSE is idle
  const [, setTick] = useState(0);
  useEffect(() => {
    if (done || error) return undefined;
    const id = setInterval(() => setTick((n) => n + 1), 1000);
    return () => clearInterval(id);
  }, [done, error]);

  const headline = error
    ? "Analysis failed"
    : done
    ? "Analysis complete"
    : "Analyzing the pull request…";

  return (
    <section
      className="card progress"
      role="status"
      aria-live="polite"
      aria-busy={!done && !error}
    >
      <div className="progress-head">
        <p className="progress-title">{headline}</p>
        {onCancel && !done && !error && (
          <button
            type="button"
            className="progress-cancel"
            onClick={onCancel}
            aria-label="Cancel the running analysis"
          >
            Cancel
          </button>
        )}
      </div>
      <ol className="progress-list">
        {STAGES.map((stage) => {
          const step = steps?.[stage] ?? defaultStep();
          const status = step.status;
          const running = status === "running";
          return (
            <li className="progress-step" key={stage} data-status={status}>
              <span className="progress-icon" aria-hidden="true">
                {!running && status === "done" ? "\u2713" : ""}
                {!running && status === "skipped" ? "\u2014" : ""}
                {!running && status === "error" ? "!" : ""}
              </span>
              <span className="progress-main">
                <span className="progress-name">{STEP_TITLES[stage] ?? stage}</span>
                {step.message && <span className="progress-msg"> — {step.message}</span>}
              </span>
              {running && typeof step.percent === "number" ? (
                <span
                  className="progress-bar"
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={step.percent}
                >
                  <span style={{ width: `${step.percent}%` }} />
                </span>
              ) : (
                <span aria-hidden="true" />
              )}
              <span className="progress-time" aria-hidden="true">
                {step.elapsed_ms > 0 ? formatMs(step.elapsed_ms) : ""}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

// Re-export the reducer helpers so the App can use them without a separate import
export { initialProgressState, reduceProgressEvent };
