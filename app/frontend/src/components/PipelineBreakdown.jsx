import { useState } from "react";
import { buildPipelineRows, cacheBadgeLabel, formatDuration } from "../utils/pipelineSteps.js";

/**
 * Collapsible card that shows what each pipeline step did, how long it took,
 * whether it was served from cache, and which model was used. Driven entirely
 * by `response.pipeline_steps`, `response.timings_ms`, `response.cache` and
 * `response.model_info`.
 *
 * @param {object} props
 * @param {object} props.response  The full /api/functions response payload.
 */
export default function PipelineBreakdown({ response }) {
  const [open, setOpen] = useState(true);
  const rows = buildPipelineRows(response);
  const cacheLabel = cacheBadgeLabel(response?.cache);
  const modelInfo = response?.model_info;
  const showModel = modelInfo && (modelInfo.name || modelInfo.repo_url);

  return (
    <section className="card pipeline" aria-labelledby="pipeline-title">
      <div className="pipeline-head">
        <h2 id="pipeline-title" className="section-title">
          Pipeline breakdown
        </h2>
        <button
          type="button"
          className="pipeline-toggle"
          aria-expanded={open}
          aria-controls="pipeline-body"
          onClick={() => setOpen((o) => !o)}
        >
          {open ? "Hide details" : "Show details"}
        </button>
      </div>

      <div className="pipeline-badges" aria-label="Cache status">
        <span
          className={`pipeline-badge ${cacheLabel !== "Cold start" ? "pipeline-badge-accent" : ""}`}
        >
          {cacheLabel}
        </span>
        {typeof response?.cache?.model_loaded === "boolean" && (
          <span className="pipeline-badge">
            Model {response.cache.model_loaded ? "in memory" : "loaded this run"}
          </span>
        )}
      </div>

      {showModel && (
        <p className="pipeline-model">
          Model:{" "}
          {modelInfo.repo_url ? (
            <a href={modelInfo.repo_url} target="_blank" rel="noreferrer">
              {modelInfo.name || modelInfo.repo_url}
            </a>
          ) : (
            <strong>{modelInfo.name}</strong>
          )}
          {modelInfo.is_finetune_of && (
            <>
              {" "}
              <span className="muted">(fine-tuned from {modelInfo.is_finetune_of})</span>
            </>
          )}
          {modelInfo.device && (
            <>
              {" "}
              <span className="muted">· device {modelInfo.device}</span>
            </>
          )}
          {modelInfo.dtype && (
            <>
              {" "}
              <span className="muted">· {modelInfo.dtype}</span>
            </>
          )}
        </p>
      )}

      {open && (
        <div id="pipeline-body" className="pipeline-table" role="table">
          {rows.map((row) => (
            <PipelineRow row={row} key={row.key} />
          ))}
        </div>
      )}
    </section>
  );
}

function PipelineRow({ row }) {
  return (
    <div className="pipeline-row" role="row">
      <div className="pipeline-name" role="cell">
        {row.title}
        {row.summary && (
          <div className="pipeline-summary">{row.summary}</div>
        )}
      </div>
      <span className="pipeline-status" data-status={row.status} role="cell">
        {row.status}
      </span>
      <span className="pipeline-time" role="cell" title={`${row.duration_ms ?? "?"} ms`}>
        {row.duration}
      </span>
    </div>
  );
}

// Re-export helpers so other components (e.g. SkippedBreakdown) can compose
export { formatDuration, buildPipelineRows, cacheBadgeLabel };
