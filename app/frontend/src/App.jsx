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
          Paste a GitHub pull request link to list every function in the code it was based on.
        </p>
      </header>

      <PrForm onSubmit={handleSubmit} loading={loading} />

      {loading && (
        <div className="status" role="status">
          <span className="spinner" aria-hidden="true" />
          Downloading the code and finding functions… The first time for a repository can take a
          minute.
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
          <FunctionList functions={result.functions} />
        </>
      )}
    </div>
  );
}
