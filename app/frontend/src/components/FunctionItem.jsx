import { useState } from "react";

export default function FunctionItem({ fn }) {
  const [open, setOpen] = useState(false);
  const displayName = fn.class_name ? `${fn.class_name}.${fn.name}` : fn.name;

  return (
    <li className="function-item">
      <div className="function-row">
        <span className="rank" aria-label={`Rank ${fn.rank}`}>
          {fn.rank}
        </span>
        <button
          className="link-button"
          onClick={() => setOpen((o) => !o)}
          aria-expanded={open}
          title={open ? "Hide code" : "Show code"}
        >
          <span className="chevron" aria-hidden="true">
            {open ? "▾" : "▸"}
          </span>
          <code className="function-name">{displayName}</code>
        </button>
        <span className="function-location">
          {fn.file}:{fn.start_line}–{fn.end_line}
        </span>
        {typeof fn.score === "number" && (
          <span className="score" title="Similarity to the pull request text (higher = more likely)">
            {fn.score.toFixed(3)}
          </span>
        )}
        <a href={fn.source_url} target="_blank" rel="noreferrer" className="github-link">
          GitHub ↗
        </a>
      </div>
      {open && (
        <pre className="code">
          <code>{fn.code}</code>
        </pre>
      )}
    </li>
  );
}
