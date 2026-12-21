import { useState } from "react";
import { ExternalIcon } from "./Icons.jsx";
import { pluralize } from "../utils/pluralize.js";

// Compact card showing the ground-truth evaluation when the PR was merged.
// Falls back to a small note explaining why evaluation isn't shown.

const HITS = [
  { k: 1, key: "hits_at_1" },
  { k: 3, key: "hits_at_3" },
  { k: 5, key: "hits_at_5" },
  { k: 10, key: "hits_at_10" },
];

export default function GroundTruthCard({ groundTruth }) {
  if (!groundTruth || typeof groundTruth !== "object") return null;
  if (groundTruth.status !== "available") {
    return <UnavailableNote groundTruth={groundTruth} />;
  }
  const first = groundTruth.first_hit_rank;
  const positiveCount = groundTruth.positive_count ?? 0;
  return (
    <section className="card gt-card" aria-labelledby="gt-title">
      <div className="gt-head">
        <h2 id="gt-title" className="section-title">
          Evaluation vs. actual PR diff
        </h2>
        <span className="muted small">
          {positiveCount} {pluralize(positiveCount, "changed function")} in the PR
        </span>
      </div>

      <div className="gt-pills" role="list" aria-label="Hits at K">
        {HITS.map(({ k, key }) => {
          const hit = Boolean(groundTruth[key]);
          return (
            <span
              role="listitem"
              key={k}
              className={`gt-pill ${hit ? "gt-pill-hit" : "gt-pill-miss"}`}
              title={
                hit
                  ? `Top-${k} contains at least one function that the PR actually changed.`
                  : `None of the top-${k} candidates were actually changed.`
              }
            >
              <span aria-hidden="true">{hit ? "\u2713" : "\u2717"}</span>
              Hits@{k}
              <strong>{hit ? "1" : "0"}</strong>
            </span>
          );
        })}
        <span
          className="gt-pill"
          title="Reciprocal rank of the first correct hit (1 / first_hit_rank)"
        >
          RR
          <strong>
            {typeof groundTruth.reciprocal_rank === "number"
              ? groundTruth.reciprocal_rank.toFixed(3)
              : "—"}
          </strong>
        </span>
      </div>

      <div className="gt-stats">
        <span className="gt-stat">
          First hit:<strong>{typeof first === "number" ? `#${first}` : "Miss"}</strong>
        </span>
        {groundTruth.changed_python_files != null && (
          <span className="gt-stat">
            {groundTruth.changed_python_files === 1
              ? "Changed Python file:"
              : "Changed Python files:"}
            <strong>{groundTruth.changed_python_files}</strong>
          </span>
        )}
      </div>

      {groundTruth.matched_functions && groundTruth.matched_functions.length > 0 && (
        <ul className="gt-matched">
          {groundTruth.matched_functions.map((m) => (
            <li key={m.id}>
              <span className="gt-matched-rank">#{m.rank}</span>
              <span>
                <div className="gt-matched-name">
                  {m.class_name ? `${m.class_name}.` : ""}
                  {m.name}
                </div>
                <div className="gt-matched-path">
                  {m.file}
                  <a
                    href={m.source_url || "#"}
                    target="_blank"
                    rel="noreferrer"
                    style={{ marginLeft: 6 }}
                    aria-label={`Open ${m.name} on GitHub`}
                  >
                    <ExternalIcon size={11} />
                  </a>
                </div>
              </span>
              <span className="gt-matched-score">
                {typeof m.score === "number" ? m.score.toFixed(3) : ""}
              </span>
            </li>
          ))}
        </ul>
      )}

      {groundTruth.unmatched_files && groundTruth.unmatched_files.length > 0 && (
        <p className="gt-note">
          <strong>Not found in the top {groundTruth.matched_functions?.length || 0}:</strong>{" "}
          {groundTruth.unmatched_files.slice(0, 8).join(", ")}
          {groundTruth.unmatched_files.length > 8 &&
            ` and ${groundTruth.unmatched_files.length - 8} more`}
        </p>
      )}
    </section>
  );
}

function UnavailableNote({ groundTruth }) {
  const reason = groundTruth.reason || defaultReason(groundTruth.status);
  return (
    <section className="card gt-card" aria-labelledby="gt-note-title">
      <h2 id="gt-note-title" className="section-title">
        Ground truth
      </h2>
      <div className="gt-empty">
        <p className="gt-empty-title">No evaluation available</p>
        <p className="muted small">{reason}</p>
      </div>
    </section>
  );
}

function defaultReason(status) {
  if (status === "not_merged") {
    return "This PR is not merged, so there is no merged diff to compare against.";
  }
  if (status === "no_python_changes") {
    return "The PR does not change any Python files, so there are no changed functions to match.";
  }
  if (status === "unavailable") {
    return "The diff for this PR could not be fetched (it may be from a fork or deleted branch).";
  }
  return "Ground truth is not available for this pull request.";
}
