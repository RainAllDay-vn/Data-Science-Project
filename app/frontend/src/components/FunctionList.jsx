import FunctionItem from "./FunctionItem.jsx";

export default function FunctionList({ functions, total, model }) {
  if (functions.length === 0) {
    return <p className="card muted">No Python functions were found in this repository.</p>;
  }

  return (
    <section className="card">
      <div className="list-header">
        <h2>Most likely places to change</h2>
      </div>
      <p className="muted">
        Top {functions.length.toLocaleString()} of {(total ?? functions.length).toLocaleString()}{" "}
        functions, ranked by <code>{model ?? "the model"}</code> (higher score = closer match to the
        pull request text).
      </p>

      <ol className="function-list">
        {functions.map((f) => (
          <FunctionItem key={f.id + f.start_line} fn={f} />
        ))}
      </ol>
    </section>
  );
}
