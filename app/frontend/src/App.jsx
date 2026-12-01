import { useState } from "react";
import { getFunctions } from "./api.js";
import PrForm from "./components/PrForm.jsx";
import PrSummary from "./components/PrSummary.jsx";
import FunctionList from "./components/FunctionList.jsx";

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function handleSubmit(prUrl) {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await getFunctions(prUrl));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="page">
      <header className="header">
        <h1>Code Locator</h1>
        <p className="subtitle">
          Paste a GitHub pull request link to see which functions it most likely needs to change.
        </p>
      </header>

      <PrForm onSubmit={handleSubmit} loading={loading} />

      {loading && (
        <div className="status" role="status">
          <span className="spinner" aria-hidden="true" />
          Downloading the code, finding functions and ranking them… The first time for a repository
          can take a few minutes.
        </div>
      )}

      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}

      {result && (
        <>
          <PrSummary pr={result.pull_request} stats={result.stats} cached={result.cached} />
          <FunctionList
            functions={result.functions}
            total={result.stats.function_count}
            model={result.model}
          />
        </>
      )}
    </div>
  );
}
