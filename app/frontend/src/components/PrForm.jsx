import { useEffect, useState } from "react";
import { LinkIcon } from "./Icons.jsx";
import {
  clearRecentSearches,
  loadRecentSearches,
  pushRecentSearch,
} from "../utils/recentSearches.js";

const PR_URL_PATTERN = /^https?:\/\/(?:www\.)?github\.com\/[\w.-]+\/[\w.-]+\/pull\/\d+/i;

const EXAMPLES = [
  {
    size: "Small",
    label: "makinacorpus/easydict#47",
    url: "https://github.com/makinacorpus/easydict/pull/47",
    title: "Fix handling of optional default value for .pop()",
    hint: "Small repo scale — fast to warm up",
  },
  {
    size: "Medium",
    label: "pallets/click#2930",
    url: "https://github.com/pallets/click/pull/2930",
    title: "Fix flag value set when is_flag=True and type is provided",
    hint: "Medium repo scale",
  },
  {
    size: "Large",
    label: "psf/requests#7433",
    url: "https://github.com/psf/requests/pull/7433",
    title: "Fix prepare_body stream detection for __getattr__-based file wrappers",
    hint: "Large repo scale — first run is a cold start and takes longer",
  },
];

const TOP_K_OPTIONS = [10, 25, 50];

export default function PrForm({
  onSubmit,
  loading,
  initialTopK = 10,
  initialIncludeModelText = false,
}) {
  const [url, setUrl] = useState("");
  const [touched, setTouched] = useState(false);
  const [topK, setTopK] = useState(initialTopK);
  const [includeModelText, setIncludeModelText] = useState(initialIncludeModelText);
  const [recent, setRecent] = useState(() => loadRecentSearches());
  const inputId = "pr-url";
  useInputFocusOnSlash(inputId);

  const trimmed = url.trim();
  const valid = PR_URL_PATTERN.test(trimmed);
  const showHint = touched && trimmed !== "" && !valid;

  function handleSubmit(e) {
    e.preventDefault();
    setTouched(true);
    if (valid && !loading) {
      const list = pushRecentSearch({ url: trimmed, title: "" });
      setRecent(list);
      onSubmit(trimmed, { topK, includeModelText });
    }
  }

  function tryExample(example) {
    setUrl(example.url);
    setTouched(false);
    if (loading) return;
    const list = pushRecentSearch({ url: example.url, title: example.label });
    setRecent(list);
    onSubmit(example.url, { topK, includeModelText });
  }

  function pickRecent(entry) {
    setUrl(entry.url);
    setTouched(false);
    if (loading) return;
    // Re-running an existing recent search moves it back to the front of the list.
    const list = pushRecentSearch({ url: entry.url, title: entry.title });
    setRecent(list);
    onSubmit(entry.url, { topK, includeModelText });
  }

  function clearHistory() {
    clearRecentSearches();
    setRecent([]);
  }

  return (
    <form className="search" onSubmit={handleSubmit} noValidate>
      <label htmlFor={inputId} className="sr-only">
        Pull request URL
      </label>
      <div className={`search-box${showHint ? " search-box-invalid" : ""}`}>
        <LinkIcon size={18} className="search-icon" />
        <input
          id={inputId}
          type="url"
          placeholder="https://github.com/owner/repo/pull/123"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          onBlur={() => setTouched(true)}
          aria-invalid={showHint}
          aria-describedby="pr-url-hint"
          autoComplete="off"
          spellCheck="false"
        />
        <button type="submit" className="btn-primary" disabled={loading || !valid}>
          {loading ? "Analyzing…" : "Find likely functions"}
        </button>
      </div>

      <div className="search-footer">
        <p id="pr-url-hint" className={showHint ? "hint hint-error" : "hint"}>
          {showHint
            ? "This should be a pull request link, like https://github.com/psf/requests/pull/6767"
            : "Public repositories only. Python functions are ranked."}
        </p>
        <div className="example-chips" role="group" aria-label="Example pull requests">
          <span className="hint">Try:</span>
          {EXAMPLES.map((example) => (
            <button
              key={example.url}
              type="button"
              className="example-chip"
              onClick={() => tryExample(example)}
              disabled={loading}
              title={`${example.title} — ${example.hint}`}
            >
              <span className={`example-size example-size-${example.size.toLowerCase()}`}>
                {example.size}
              </span>
              {example.label}
            </button>
          ))}
        </div>
      </div>

      <div className="form-extras" role="group" aria-label="Search options">
        <label>
          Top&nbsp;
          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            disabled={loading}
          >
            {TOP_K_OPTIONS.map((k) => (
              <option key={k} value={k}>
                {k}
              </option>
            ))}
          </select>
        </label>
        <label className="toolbar-toggle">
          <input
            type="checkbox"
            checked={includeModelText}
            onChange={(e) => setIncludeModelText(e.target.checked)}
            disabled={loading}
          />
          Show model input
        </label>
      </div>

      {recent.length > 0 && (
        <div className="recent" aria-label="Recent searches">
          <span className="recent-label">Recent:</span>
          {recent.slice(0, 6).map((entry) => (
            <button
              key={entry.url + entry.ts}
              type="button"
              className="recent-chip"
              onClick={() => pickRecent(entry)}
              disabled={loading}
              title={entry.title || entry.url}
            >
              {entry.label}
            </button>
          ))}
          <button
            type="button"
            className="recent-clear"
            onClick={clearHistory}
            disabled={loading}
          >
            Clear history
          </button>
        </div>
      )}
    </form>
  );
}

/**
 * Pressing `/` anywhere outside an editable element focuses the URL input.
 * Matches the GitHub-style keyboard hint users expect.
 */
function useInputFocusOnSlash(inputId) {
  // Returning a callback ref so the parent can attach it; we use the id-based
  // focus as the source of truth (so we don't have to expose the ref up here).
  useEffect(() => {
    function onKey(e) {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (
        t instanceof HTMLElement &&
        (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.tagName === "SELECT" || t.isContentEditable)
      ) {
        return;
      }
      const el = document.getElementById(inputId);
      if (el) {
        e.preventDefault();
        el.focus();
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [inputId]);
  return undefined;
}
