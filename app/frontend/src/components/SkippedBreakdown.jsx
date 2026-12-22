/**
 * Compact, expandable breakdown of skipped/excluded files and the counts the
 * pipeline collected. Shown inside Pipeline / PrSummary when those fields are
 * available.
 */
export default function SkippedBreakdown({ stats }) {
  if (!stats) return null;
  const cells = [
    { label: "Python files", value: stats.python_files ?? 0 },
    { label: "Test files excluded", value: stats.test_files_excluded ?? 0 },
    { label: "Skipped (too big)", value: stats.skipped_too_big ?? 0 },
    { label: "Skipped (invalid Python)", value: stats.skipped_invalid_python ?? 0 },
    { label: "Skipped (other)", value: stats.skipped_other ?? 0 },
    { label: "Async functions skipped", value: stats.async_functions_skipped ?? 0 },
    { label: "Classes seen", value: stats.classes_seen ?? 0 },
    { label: "Total skipped files", value: stats.skipped_files ?? 0 },
  ];

  return (
    <details className="skipped">
      <summary className="skipped-head">
        <strong>Skipped & excluded breakdown</strong>
        <span className="muted small">click to expand</span>
      </summary>
      <div className="skipped-grid">
        {cells.map((c) => (
          <div className="skipped-cell" key={c.label}>
            <strong>{c.value.toLocaleString()}</strong>
            {c.label}
          </div>
        ))}
      </div>
    </details>
  );
}
