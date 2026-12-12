import { useEffect, useState } from "react";
import { getFunctions } from "./api.js";
import PrForm from "./components/PrForm.jsx";
import PrSummary from "./components/PrSummary.jsx";
import FunctionList from "./components/FunctionList.jsx";
import { AlertIcon, LogoIcon, MoonIcon, SunIcon } from "./components/Icons.jsx";

// Light by default, like the HUST website. The choice is remembered in this browser.
function useTheme() {
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("theme") === "dark" ? "dark" : "light";
    } catch {
      return "light";
    }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // Storage can be blocked; the theme still works for this visit
    }
  }, [theme]);
  return [theme, () => setTheme((t) => (t === "dark" ? "light" : "dark"))];
}

function Loading() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const id = setInterval(() => setSeconds((s) => s + 1), 1000);
    return () => clearInterval(id);
  }, []);
  const elapsed = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;

  return (
    <section className="card loading" role="status" aria-live="polite">
      <div className="loading-head">
        <span className="spinner" aria-hidden="true" />
        <div>
          <p className="loading-title">Analyzing the pull request…</p>
          <p className="muted small">
            Reading the PR, downloading the code, finding functions and ranking them. The first
            search on a repository can take a few minutes; later ones are instant.
          </p>
        </div>
        <span className="elapsed" aria-label={`Elapsed ${elapsed}`}>
          {elapsed}
        </span>
      </div>
      <div className="skeleton-list" aria-hidden="true">
        {[0, 1, 2, 3].map((i) => (
          <div className="skeleton-row" key={i} style={{ opacity: 1 - i * 0.2 }}>
            <span className="skeleton skeleton-rank" />
            <span className="skeleton skeleton-text" />
            <span className="skeleton skeleton-bar" />
          </div>
        ))}
      </div>
    </section>
  );
}

function HowItWorks() {
  const steps = [
    ["Read the pull request", "Its title and description describe the problem to fix."],
    ["Find every function", "In the code before the PR, with the same rules as our training data."],
    ["Rank by relevance", "A code search model scores each function against the PR text."],
  ];
  return (
    <section aria-labelledby="how-title">
      <h2 id="how-title" className="section-title how-title">
        How it works
      </h2>
      <div className="how">
        {steps.map(([title, text], i) => (
          <div className="how-step" key={title}>
            <span className="how-num">{i + 1}</span>
            <h3>{title}</h3>
            <p className="muted small">{text}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [theme, toggleTheme] = useTheme();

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

  const idle = !loading && !error && !result;

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <span className="logo" aria-hidden="true">
            <LogoIcon size={18} />
          </span>
          <span className="brand">Code Locator</span>
          <span className="topbar-tag">Function ranking</span>
          <button
            type="button"
            className="theme-toggle"
            onClick={toggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            title={theme === "dark" ? "Light mode" : "Dark mode"}
          >
            {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
          </button>
        </div>
      </header>

      <main className="page">
        <section className="hero">
          <p className="eyebrow">Issue localization · Data Science Project</p>
          <h1>Find the code a pull request needs to change</h1>
          <p className="subtitle">
            Paste a GitHub pull request. Every Python function in the code it started from is
            ranked by how likely it is to need changing.
          </p>
          <PrForm onSubmit={handleSubmit} loading={loading} />
        </section>

        {loading && <Loading />}

        {error && (
          <div className="alert" role="alert">
            <AlertIcon size={18} />
            <div>
              <p className="alert-title">Could not analyze this pull request</p>
              <p className="alert-text">{error}</p>
            </div>
          </div>
        )}

        {result && (
          <div className="results-wrap">
            <PrSummary pr={result.pull_request} stats={result.stats} cached={result.cached} />
            <FunctionList
              functions={result.functions}
              total={result.stats.function_count}
              model={result.model}
            />
          </div>
        )}

        {idle && <HowItWorks />}
      </main>

      <footer className="footer">
        Functions are found with the same code as the training pipeline and ranked with a
        CodeRankEmbed-based code search model.
      </footer>
    </div>
  );
}
