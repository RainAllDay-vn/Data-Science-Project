import FunctionItem from "./FunctionItem.jsx";

export default function FunctionList({ functions, total, model }) {
  if (functions.length === 0) {
    return (
      <section className="card empty">
        <h2>No Python functions found</h2>
        <p className="muted">
          This repository has no Python functions outside test files at this version.
        </p>
      </section>
    );
  }

  // Bars are drawn relative to the best match, so the top result is always full width
  const topScore = Math.max(...functions.map((f) => f.score ?? 0), 1e-6);

  return (
    <section className="card results" aria-labelledby="results-title">
      <div className="results-head">
        <div>
          <h2 id="results-title" className="section-title">
            Most likely places to change
          </h2>
          <p className="muted small">
            Top {functions.length.toLocaleString()} of {(total ?? functions.length).toLocaleString()}{" "}
            functions · ranked by <code className="model-name">{model ?? "the model"}</code>
          </p>
        </div>
        <p
          className="score-note"
          title="Cosine similarity between the pull request text and each function. Compare scores within one pull request only."
        >
          Score = match with the PR text
        </p>
      </div>

      <ol className="function-list">
        {functions.map((f) => (
          <FunctionItem key={f.id + f.start_line} fn={f} topScore={topScore} />
        ))}
      </ol>
    </section>
  );
}
