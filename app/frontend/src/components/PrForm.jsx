import { useState } from "react";
import { LinkIcon } from "./Icons.jsx";

const PR_URL_PATTERN = /^https?:\/\/(www\.)?github\.com\/[\w.-]+\/[\w.-]+\/pull\/\d+/;

// A small repository whose answer is known: the PR fixes EasyDict.pop
const EXAMPLE = {
  label: "makinacorpus/easydict#47",
  url: "https://github.com/makinacorpus/easydict/pull/47",
};

export default function PrForm({ onSubmit, loading }) {
  const [url, setUrl] = useState("");
  const [touched, setTouched] = useState(false);

  const trimmed = url.trim();
  const valid = PR_URL_PATTERN.test(trimmed);
  const showHint = touched && trimmed !== "" && !valid;

  function handleSubmit(e) {
    e.preventDefault();
    setTouched(true);
    if (valid && !loading) onSubmit(trimmed);
  }

  function tryExample() {
    setUrl(EXAMPLE.url);
    setTouched(false);
    if (!loading) onSubmit(EXAMPLE.url);
  }

  return (
    <form className="search" onSubmit={handleSubmit} noValidate>
      <label htmlFor="pr-url" className="sr-only">
        Pull request URL
      </label>
      <div className={`search-box${showHint ? " search-box-invalid" : ""}`}>
        <LinkIcon size={18} className="search-icon" />
        <input
          id="pr-url"
          type="url"
          placeholder="https://github.com/owner/repo/pull/123"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          onBlur={() => setTouched(true)}
          aria-invalid={showHint}
          aria-describedby="pr-url-hint"
          autoComplete="off"
          spellCheck="false"
          autoFocus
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
        <p className="hint">
          Try{" "}
          <button type="button" className="example-chip" onClick={tryExample} disabled={loading}>
            {EXAMPLE.label}
          </button>
        </p>
      </div>
    </form>
  );
}
