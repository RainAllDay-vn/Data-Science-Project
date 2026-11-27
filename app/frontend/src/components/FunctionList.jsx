import { useMemo, useState } from "react";
import FunctionItem from "./FunctionItem.jsx";

const PAGE_SIZE = 100;

export default function FunctionList({ functions }) {
  const [query, setQuery] = useState("");
  const [visible, setVisible] = useState(PAGE_SIZE);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return functions;
    return functions.filter((f) => f.id.toLowerCase().includes(q));
  }, [functions, query]);

  if (functions.length === 0) {
    return <p className="card muted">No Python functions were found in this repository.</p>;
  }

  return (
    <section className="card">
      <div className="list-header">
        <h2>Functions</h2>
        <input
          type="search"
          placeholder="Filter by name or file…"
          aria-label="Filter functions"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setVisible(PAGE_SIZE);
          }}
        />
      </div>
      <p className="muted">
        Showing {Math.min(visible, filtered.length).toLocaleString()} of{" "}
        {filtered.length.toLocaleString()}
        {query && ` matching "${query}"`}
      </p>

      <ul className="function-list">
        {filtered.slice(0, visible).map((f) => (
          <FunctionItem key={f.id + f.start_line} fn={f} />
        ))}
      </ul>

      {visible < filtered.length && (
        <button className="secondary" onClick={() => setVisible((v) => v + PAGE_SIZE)}>
          Show {Math.min(PAGE_SIZE, filtered.length - visible)} more
        </button>
      )}
    </section>
  );
}
