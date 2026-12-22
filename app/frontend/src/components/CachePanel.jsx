import { useEffect, useRef, useState } from "react";
import { clearCache, getCacheInfo } from "../utils/api.js";
import { pluralize } from "../utils/pluralize.js";

function formatBytes(n) {
  if (!Number.isFinite(n)) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
  return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

/**
 * Compact "Cache" popover in the top bar.
 *
 * PoC scope: only "Clear all cache" is exposed in the UI (the API still
 * accepts the granular "embeddings" / "functions" targets — see `api.js`).
 * The two-step confirm remains: click the button to arm, click again to
 * actually DELETE.
 */
export default function CachePanel() {
  const [open, setOpen] = useState(false);
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [pending, setPending] = useState(false); // "Clear all" armed
  const [busy, setBusy] = useState(false);
  const popoverRef = useRef(null);

  // Close on outside click
  useEffect(() => {
    if (!open) return undefined;
    function onClick(e) {
      if (!popoverRef.current?.contains(e.target)) setOpen(false);
    }
    window.addEventListener("mousedown", onClick);
    return () => window.removeEventListener("mousedown", onClick);
  }, [open]);

  async function refresh() {
    setLoading(true);
    setError(null);
    try {
      setInfo(await getCacheInfo());
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setLoading(false);
    }
  }

  async function onConfirm() {
    setBusy(true);
    setError(null);
    try {
      await clearCache("all", { confirm: true });
      setPending(false);
      await refresh();
    } catch (e) {
      setError(e.message || String(e));
    } finally {
      setBusy(false);
    }
  }

  function onToggle() {
    const next = !open;
    setOpen(next);
    if (next) refresh();
  }

  return (
    <div className="cache-popover" ref={popoverRef}>
      <button
        type="button"
        className="cache-toggle"
        aria-expanded={open}
        onClick={onToggle}
      >
        Cache
      </button>
      {open && (
        <div className="cache-drawer" role="dialog" aria-label="Cache panel">
          <div className="cache-drawer-head">
            <h3>Cache</h3>
            <button
              type="button"
              className="cache-btn cache-btn-small"
              onClick={refresh}
              disabled={loading}
              aria-label="Refresh cache info"
            >
              {loading ? "Loading…" : "Refresh"}
            </button>
          </div>
          {error && (
            <p className="cache-status" style={{ color: "var(--closed)" }}>
              {error}
            </p>
          )}
          {info && (
            <>
              <div className="cache-summary">
                <span>
                  <strong>{info.entry_count}</strong> {pluralize(info.entry_count, "entry")}
                </span>
                <span>
                  <strong>{formatBytes(info.total_bytes)}</strong> on disk
                </span>
              </div>
              {info.entries.length > 0 && (
                <ul className="cache-list">
                  {info.entries.slice(0, 8).map((e, i) => (
                    <li key={i}>
                      {e.owner}/{e.repo} @ {e.sha?.slice(0, 7)}
                      {e.embedding_models?.length
                        ? ` · ${e.embedding_models.join(", ")}`
                        : ""}
                    </li>
                  ))}
                </ul>
              )}
            </>
          )}

          {!pending && (
            <div className="cache-actions" role="group" aria-label="Clear cache">
              <button
                type="button"
                className="cache-btn cache-btn-danger"
                disabled={busy || loading || !info}
                onClick={() => setPending(true)}
              >
                Clear all cache
              </button>
            </div>
          )}

          {pending && (
            <div className="cache-actions" role="alertdialog" aria-label="Confirm cache clear">
              <span className="muted small cache-confirm-text">
                Really clear all cached data? This cannot be undone.
              </span>
              <button
                type="button"
                className="cache-btn cache-btn-danger"
                disabled={busy}
                onClick={onConfirm}
              >
                {busy ? "Clearing…" : "Yes, clear all"}
              </button>
              <button
                type="button"
                className="cache-btn"
                disabled={busy}
                onClick={() => setPending(false)}
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
