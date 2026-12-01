export default function PrSummary({ pr, stats, cached }) {
  const state = pr.merged ? "merged" : pr.state;
  return (
    <section className="card summary">
      <div className="summary-title">
        <span className={`badge badge-${state}`}>{state}</span>
        <a href={pr.html_url} target="_blank" rel="noreferrer">
          {pr.owner}/{pr.repo}#{pr.number}
        </a>
        <span className="pr-title">{pr.title}</span>
      </div>
      <p className="muted">
        Code version: <code>{pr.base_sha.slice(0, 7)}</code> on <code>{pr.base_ref}</code> (before
        this pull request's changes){cached ? " · loaded from cache" : ""}
      </p>
      <dl className="stats">
        <div>
          <dt>Functions</dt>
          <dd>{stats.function_count.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Python files</dt>
          <dd>{stats.python_files.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Skipped files</dt>
          <dd>{stats.skipped_files.toLocaleString()}</dd>
        </div>
        <div>
          <dt>Test files left out</dt>
          <dd>{(stats.test_files_excluded ?? 0).toLocaleString()}</dd>
        </div>
      </dl>
    </section>
  );
}
