import { useState } from "react";
import { CheckIcon, CodeIcon, CopyIcon, ExternalIcon } from "./Icons.jsx";
import HighlightedCode from "./HighlightedCode.jsx";

function useCopy(text) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard can be blocked (e.g. not on localhost/https); nothing else to do
    }
  }
  return { copied, copy };
}

function CopyButton({ value, label }) {
  const { copied, copy } = useCopy(value);
  return (
    <button
      type="button"
      className="btn-icon"
      onClick={copy}
      title={copied ? "Copied" : `Copy ${label}: ${value}`}
      aria-label={copied ? `${label} copied` : `Copy ${label}`}
      disabled={!value}
    >
      {copied ? <CheckIcon size={15} /> : <CopyIcon size={15} />}
    </button>
  );
}

export default function FunctionItem({ fn, topScore, showModelText }) {
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState("code"); // "code" | "model_text"
  const hasScore = typeof fn.score === "number";
  const relative = hasScore ? Math.max(0, fn.score) / topScore : 0;
  const codeId = `code-${fn.rank}`;
  const isGroundTruth = fn.is_ground_truth === true;
  const hasModelText = typeof fn.model_text === "string" && fn.model_text.length > 0;

  return (
    <li
      className={[
        "fn",
        fn.rank === 1 ? "fn-top" : "",
        open ? "fn-open" : "",
        isGroundTruth ? "fn-ground-truth" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      data-rank={fn.rank}
      data-ground-truth={isGroundTruth ? "true" : undefined}
    >
      <div className="fn-row">
        <span className="rank" aria-label={`Rank ${fn.rank}`}>
          {fn.rank}
        </span>

        <div className="fn-main">
          <div className="fn-name">
            {fn.class_name && <span className="fn-class">{fn.class_name}.</span>}
            <span className="fn-method">{fn.name}</span>
            {isGroundTruth && (
              <span
                className="fn-ground-truth-badge"
                title="This function was actually changed by the pull request"
              >
                Actual edit
              </span>
            )}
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
          <CopyButton value={fn.id} label="function id" />
          <CopyButton value={fn.file} label="file path" />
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
          {showModelText && hasModelText ? (
            <div className="fn-code-tabs" role="tablist" aria-label="Code view">
              <button
                type="button"
                role="tab"
                className="fn-tab"
                aria-selected={tab === "code"}
                onClick={() => setTab("code")}
              >
                Formatted code
              </button>
              <button
                type="button"
                role="tab"
                className="fn-tab"
                aria-selected={tab === "model_text"}
                onClick={() => setTab("model_text")}
              >
                Exact model input
              </button>
            </div>
          ) : null}

          {showModelText && !hasModelText ? (
            <div className="fn-model-text-missing">
              This pull request was ranked without <code>include_model_text</code>. Toggle
              "Show model input" in the form to fetch the exact text the model saw.
            </div>
          ) : null}

          {(!showModelText || tab === "code" || !hasModelText) && (
            <HighlightedCode code={fn.code} startLine={fn.start_line} />
          )}
          {showModelText && hasModelText && tab === "model_text" && (
            <HighlightedCode code={fn.model_text} startLine={1} />
          )}
        </div>
      )}
    </li>
  );
}
