import { useState } from "react";

const PR_URL_PATTERN = /^https?:\/\/(www\.)?github\.com\/[\w.-]+\/[\w.-]+\/pull\/\d+/;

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

  return (
    <form className="form" onSubmit={handleSubmit} noValidate>
      <label htmlFor="pr-url">Pull request URL</label>
      <div className="form-row">
        <input
          id="pr-url"
          type="url"
          placeholder="https://github.com/owner/repo/pull/123"
          value={url}
          onChange={(e) => setUrl(e.target.value)}
          onBlur={() => setTouched(true)}
          aria-invalid={showHint}
          aria-describedby="pr-url-hint"
          autoFocus
        />
        <button type="submit" disabled={loading || !valid}>
          {loading ? "Working…" : "Get functions"}
        </button>
      </div>
      <p id="pr-url-hint" className={showHint ? "hint hint-error" : "hint"}>
        {showHint
          ? "This should be a pull request link, like https://github.com/psf/requests/pull/6767"
          : "Public repositories only. Python files are scanned."}
      </p>
    </form>
  );
}
