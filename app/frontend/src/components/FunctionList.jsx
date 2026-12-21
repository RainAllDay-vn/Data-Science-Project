import { useMemo, useState } from "react";
import FunctionItem from "./FunctionItem.jsx";
import { filterFunctions } from "../utils/functionFilters.js";

const TOP_K_OPTIONS = [10, 25, 50];

/**
 * Top-N candidates list with a small toolbar for filtering, picking a new
 * top_k (which re-fetches), and (when ground truth is available) hiding
 * everything except functions the PR actually changed.
 */
export default function FunctionList({
  functions,
  total,
  model,
  groundTruthAvailable,
  topK,
  onChangeTopK,
  showModelText,
  resultsHeadingRef,
}) {
  const [query, setQuery] = useState("");
  const [onlyEdits, setOnlyEdits] = useState(false);
  const [showFilters, setShowFilters] = useState(false);

  const visible = useMemo(
    () => filterFunctions(functions ?? [], query, { onlyEdits }),
    [functions, query, onlyEdits]
  );

  if ((functions ?? []).length === 0) {
    return (
      <section className="card empty">
        <h2>No Python functions found</h2>
        <p className="muted">
          This repository has no Python functions outside test files at this version.
        </p>
      </section>
    );
  }

  const topScore = Math.max(...(functions ?? []).map((f) => f.score ?? 0), 1e-6);

  return (
    <section className="card results" aria-labelledby="results-title">
      <div className="results-head">
        <div>
          <h2 id="results-title" className="section-title" tabIndex={-1} ref={resultsHeadingRef}>
            Most likely places to change
          </h2>
          <p className="muted small">
            Top {functions.length.toLocaleString()} of {(total ?? functions.length).toLocaleString()}{" "}
            functions · ranked by <code className="model-name">{model ?? "the model"}</code>
          </p>
        </div>
        <p
          className="score-note"
          title="Cosine similarity between the pull request text and each function. Compare scores within one pull request only."
        >
          Score = match with the PR text
        </p>
      </div>

      <div className="results-toolbar">
        <button
          type="button"
          className="btn-ghost"
          aria-expanded={showFilters}
          onClick={() => setShowFilters((s) => !s)}
        >
          {showFilters ? "Hide filters" : "Filter"}
        </button>
        {showFilters && (
          <>
            <label className="toolbar-control filter-control" htmlFor="filter-input">
              <span className="sr-only">Filter by name, class, or file</span>
              <input
                id="filter-input"
                className="filter-input"
                type="search"
                placeholder="Filter by name, class, or file…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <label className="toolbar-toggle">
              <input
                type="checkbox"
                checked={onlyEdits}
                onChange={(e) => setOnlyEdits(e.target.checked)}
                disabled={!groundTruthAvailable}
              />
              Only actual edits
              {!groundTruthAvailable && (
                <span className="muted small" style={{ marginLeft: 4 }}>
                  (no ground truth)
                </span>
              )}
            </label>
          </>
        )}
        <label className="toolbar-control" htmlFor="topk-select">
          Top&nbsp;
          <select
            id="topk-select"
            value={topK}
            onChange={(e) => onChangeTopK?.(Number(e.target.value))}
          >
            {TOP_K_OPTIONS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
        {showFilters && (query.trim() || onlyEdits) && (
          <span className="toolbar-empty">
            showing {visible.length} of {functions.length}
          </span>
        )}
      </div>

      <ol className="function-list">
        {visible.length > 0 ? (
          visible.map((f) => (
            <FunctionItem
              key={f.id + f.start_line}
              fn={f}
              topScore={topScore}
              showModelText={showModelText}
            />
          ))
        ) : (
          <li className="empty" style={{ padding: "20px 24px" }}>
            <p className="muted">No functions match your filter.</p>
          </li>
        )}
      </ol>
    </section>
  );
}
