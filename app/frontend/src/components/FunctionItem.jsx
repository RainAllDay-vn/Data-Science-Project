import { useState } from "react";
import { CheckIcon, CodeIcon, CopyIcon, ExternalIcon } from "./Icons.jsx";

function CodeBlock({ code, startLine }) {
  const lines = code.split("\n");
  return (
    <pre className="code" tabIndex={0} aria-label="Function source code">
      <code>
        {lines.map((line, i) => (
          <span className="code-line" key={i}>
            <span className="ln" aria-hidden="true">
              {startLine + i}
            </span>
            {line || " "}
            {"\n"}
          </span>
        ))}
      </code>
    </pre>
  );
}

export default function FunctionItem({ fn, topScore }) {
  const [open, setOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const hasScore = typeof fn.score === "number";
  const relative = hasScore ? Math.max(0, fn.score) / topScore : 0;
  const codeId = `code-${fn.rank}`;

  async function copyId() {
    try {
      await navigator.clipboard.writeText(fn.id);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard can be blocked (e.g. not on localhost/https); nothing else to do
    }
  }

  return (
    <li className={`fn${fn.rank === 1 ? " fn-top" : ""}${open ? " fn-open" : ""}`}>
      <div className="fn-row">
        <span className="rank" aria-label={`Rank ${fn.rank}`}>
          {fn.rank}
        </span>

        <div className="fn-main">
          <div className="fn-name">
            {fn.class_name && <span className="fn-class">{fn.class_name}.</span>}
            <span className="fn-method">{fn.name}</span>
          </div>
          <div className="fn-path">
            {fn.file}
            <span className="fn-lines">
              :{fn.start_line}–{fn.end_line}
            </span>
          </div>
        </div>

        {hasScore && (
          <div
            className="fn-score"
            title={`Score ${fn.score.toFixed(4)}: similarity to the pull request text`}
          >
            <span className="score-value">{fn.score.toFixed(3)}</span>
            <span className="score-bar" aria-hidden="true">
              <span style={{ width: `${Math.round(relative * 100)}%` }} />
            </span>
          </div>
        )}

        <div className="fn-actions">
          <button
            type="button"
            className="btn-ghost"
            onClick={() => setOpen((o) => !o)}
            aria-expanded={open}
            aria-controls={codeId}
          >
            <CodeIcon size={15} />
            <span>{open ? "Hide code" : "Code"}</span>
          </button>
          <button
            type="button"
            className="btn-icon"
            onClick={copyId}
            title={copied ? "Copied" : `Copy id: ${fn.id}`}
            aria-label={copied ? "Function id copied" : "Copy function id"}
          >
            {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
          </button>
          <a
            href={fn.source_url}
            target="_blank"
            rel="noreferrer"
            className="btn-icon"
            title="Open these lines on GitHub"
            aria-label={`Open ${fn.name} on GitHub`}
          >
            <ExternalIcon size={15} />
          </a>
        </div>
      </div>

      {open && (
        <div id={codeId} className="fn-code">
          <CodeBlock code={fn.code} startLine={fn.start_line} />
        </div>
      )}
    </li>
  );
}
