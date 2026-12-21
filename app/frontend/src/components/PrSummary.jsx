import { useState } from "react";
import { BranchIcon, CheckIcon, CommitIcon, CopyIcon, ExternalIcon } from "./Icons.jsx";
import SkippedBreakdown from "./SkippedBreakdown.jsx";

function Stat({ label, value, hint }) {
  return (
    <div className="stat" title={hint}>
      <dt>{label}</dt>
      <dd>{(value ?? 0).toLocaleString()}</dd>
    </div>
  );
}

function CopyButton({ value, label }) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    if (!value) return;
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // ignored
    }
  }
  return (
    <button
      type="button"
      className="btn-icon"
      onClick={copy}
      title={copied ? "Copied" : `Copy ${label}`}
      aria-label={copied ? `${label} copied` : `Copy ${label}`}
    >
      {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
    </button>
  );
}

function BodyPreview({ body }) {
  const [expanded, setExpanded] = useState(false);
  const trimmed = (body || "").trim();
  if (!trimmed) return null;
  const long = trimmed.length > 320;
  return (
    <div className="body-preview">
      <p className={`body-preview-text${expanded ? " expanded" : ""}`}>{trimmed}</p>
      {long && (
        <button
          type="button"
          className="body-preview-toggle"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? "Show less" : "Show more"}
        </button>
      )}
    </div>
  );
}

function ModelInputBlock({ query, queryPrefix }) {
  if (!query) return null;
  return (
    <div className="query-block" aria-label="Inspect model input">
      <div className="query-block-title">Inspect model input</div>
      {queryPrefix && (
        <pre className="query-prefix" aria-label="Query prefix">
          {queryPrefix}
        </pre>
      )}
      <p className="query-text">{query.text || `${query.title || ""}\n${query.body || ""}`.trim()}</p>
      <div className="query-meta">
        {typeof query.title_chars === "number" && <span>title: {query.title_chars} chars</span>}
        {typeof query.body_chars === "number" && <span>body: {query.body_chars} chars</span>}
        {typeof query.total_chars === "number" && <span>total: {query.total_chars} chars</span>}
      </div>
    </div>
  );
}

export default function PrSummary({ pr, stats, cached, query, queryPrefix, modelInfo, modelTextRequested }) {
  const [showQuery, setShowQuery] = useState(false);
  // Defensive default: an empty pr.state means the backend didn't say, so we
  // label the badge "open" (GitHub's default for a fresh PR) instead of crashing.
  const rawState = pr.merged ? "merged" : pr.state;
  const state = rawState && rawState.length > 0 ? rawState : "open";

  return (
    <section className="card summary" aria-labelledby="pr-title">
      <div className="summary-head">
        <span className={`badge badge-${state}`}>{state}</span>
        <a className="repo-link" href={pr.html_url} target="_blank" rel="noreferrer">
          {pr.owner}/{pr.repo}
          <span className="pr-number">#{pr.number}</span>
          <ExternalIcon size={13} />
        </a>
        <div className="summary-actions">
          <CopyButton value={pr.html_url} label="PR URL" />
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setShowQuery((v) => !v)}
            aria-expanded={showQuery}
          >
            {showQuery ? "Hide model input" : "Inspect model input"}
          </button>
        </div>
      </div>
      <h2 id="pr-title" className="pr-title">
        {pr.title}
      </h2>

      <div className="meta">
        <span className="chip" title="Branch the pull request was merged into">
          <BranchIcon size={13} />
          {pr.base_ref}
        </span>
        <span className="chip" title="Code version analyzed: the commit before this pull request's changes">
          <CommitIcon size={13} />
          <code>{pr.base_sha.slice(0, 7)}</code>
        </span>
        {cached && (
          <span
            className="chip chip-accent"
            title="This code version was analyzed before, so results were instant"
          >
            Cached
          </span>
        )}
      </div>

      {modelInfo && (modelInfo.name || modelInfo.repo_url) && (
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
            <span className="muted"> (fine-tuned from {modelInfo.is_finetune_of})</span>
          )}
          {modelInfo.device && <span className="muted"> · device {modelInfo.device}</span>}
          {modelInfo.dtype && <span className="muted"> · {modelInfo.dtype}</span>}
        </p>
      )}

      {showQuery && <ModelInputBlock query={query} queryPrefix={queryPrefix ?? modelInfo?.query_prefix} />}

      <BodyPreview body={pr.body} />

      <dl className="stats">
        <Stat label="Functions ranked" value={stats.function_count} />
        <Stat label="Python files" value={stats.python_files} />
        <Stat
          label="Test files left out"
          value={stats.test_files_excluded}
          hint="Test files are not candidates, same as in the training data"
        />
        <Stat
          label="Skipped files"
          value={stats.skipped_files}
          hint="Files over 1 MB or not valid Python 3"
        />
      </dl>

      <SkippedBreakdown stats={stats} />
    </section>
  );
}
