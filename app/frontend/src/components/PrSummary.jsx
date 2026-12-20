import { BoltIcon, BranchIcon, CommitIcon, ExternalIcon } from "./Icons.jsx";

function Stat({ label, value, hint }) {
  return (
    <div className="stat" title={hint}>
      <dt>{label}</dt>
      <dd>{(value ?? 0).toLocaleString()}</dd>
    </div>
  );
}

export default function PrSummary({ pr, stats, cached }) {
  const state = pr.merged ? "merged" : pr.state;
  return (
    <section className="card summary" aria-labelledby="pr-title">
      <div className="summary-head">
        <span className={`badge badge-${state}`}>{state}</span>
        <a className="repo-link" href={pr.html_url} target="_blank" rel="noreferrer">
          {pr.owner}/{pr.repo}
          <span className="pr-number">#{pr.number}</span>
          <ExternalIcon size={13} />
        </a>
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
          <span className="chip chip-accent" title="This code version was analyzed before, so results were instant">
            <BoltIcon size={13} />
            Cached
          </span>
        )}
      </div>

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
    </section>
  );
}
