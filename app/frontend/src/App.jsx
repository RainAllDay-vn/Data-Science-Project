import { useCallback, useEffect, useRef, useState } from "react";
import {
  generateRequestId,
  getFunctions,
  progressUrlFor,
} from "./utils/api.js";
import {
  initialProgressState,
  reduceProgressEvent,
  reflectFinalProgress,
} from "./utils/progressReducer.js";
import PrForm from "./components/PrForm.jsx";
import PrSummary from "./components/PrSummary.jsx";
import FunctionList from "./components/FunctionList.jsx";
import ProgressChecklist from "./components/ProgressChecklist.jsx";
import PipelineBreakdown from "./components/PipelineBreakdown.jsx";
import GroundTruthCard from "./components/GroundTruthCard.jsx";
import ScoreDistribution from "./components/ScoreDistribution.jsx";
import CachePanel from "./components/CachePanel.jsx";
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

function errorHint(status) {
  if (status === 401) return "Add a GITHUB_TOKEN to backend .env and restart the server.";
  if (status === 403) return "Your token may be missing scopes or the repo is private.";
  if (status === 404) return "The PR may be from a deleted fork or a private repository.";
  if (status === 429)
    return "GitHub is rate-limiting requests. Add a GITHUB_TOKEN or wait a minute and retry.";
  if (status === 503) return "The ranking model isn't available on the server.";
  return null;
}

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [errorStatus, setErrorStatus] = useState(null);
  const [theme, toggleTheme] = useTheme();
  const [progress, setProgress] = useState(initialProgressState);
  const [lastRequest, setLastRequest] = useState(null); // {prUrl, topK, includeModelText}
  const [topK, setTopK] = useState(10);
  const [showModelText, setShowModelText] = useState(false);

  const abortRef = useRef(null);
  const eventSourceRef = useRef(null);
  const resultsHeadingRef = useRef(null);

  function closeEventSource() {
    if (eventSourceRef.current) {
      try {
        eventSourceRef.current.close();
      } catch {
        // ignored
      }
      eventSourceRef.current = null;
    }
  }

  function cancelInFlight() {
    if (abortRef.current) {
      try {
        abortRef.current.abort();
      } catch {
        // ignored
      }
      abortRef.current = null;
    }
    closeEventSource();
    setLoading(false);
  }

  // Always clean up on unmount
  useEffect(() => {
    return () => {
      cancelInFlight();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Move focus to the results heading once results land (so screen readers
  // and keyboard users land somewhere sensible after the long wait).
  useEffect(() => {
    if (result && resultsHeadingRef.current) {
      resultsHeadingRef.current.focus({ preventScroll: true });
    }
  }, [result]);

  async function handleSubmit(prUrl, { topK: newTopK, includeModelText: newIncludeModelText } = {}) {
    // Cancel any in-flight request first
    cancelInFlight();

    const reqId = generateRequestId();
    const controller = new AbortController();
    abortRef.current = controller;
    setTopK(newTopK ?? 10);
    setShowModelText(Boolean(newIncludeModelText));
    setLastRequest({ prUrl, topK: newTopK ?? 10, includeModelText: Boolean(newIncludeModelText), requestId: reqId });

    setLoading(true);
    setError(null);
    setErrorStatus(null);
    setResult(null);
    setProgress(initialProgressState());

    // Open SSE early so we can show progress while the POST is in flight.
    // EventSource is a browser global; guard for SSR / tests.
    if (typeof EventSource !== "undefined") {
      try {
        const es = new EventSource(progressUrlFor(reqId));
        es.onmessage = (e) => {
          try {
            const event = JSON.parse(e.data);
            setProgress((prev) => reduceProgressEvent(prev, event));
          } catch {
            // ignore malformed payloads
          }
        };
        es.onerror = () => {
          // Graceful fallback: if SSE drops, the POST will still complete;
          // we just won't get live progress. Don't surface a noisy error.
          closeEventSource();
        };
        eventSourceRef.current = es;
      } catch {
        // EventSource unavailable (older browser, Node test). Continue without it.
      }
    }

    try {
      const data = await getFunctions(prUrl, {
        includeModelText: Boolean(newIncludeModelText),
        topK: newTopK ?? 10,
        requestId: reqId,
        signal: controller.signal,
      });
      setResult(data);
      // Reflect the (possibly richer) progress info the backend sent in the final response
      if (Array.isArray(data?.pipeline_steps) || data?.timings_ms) {
        setProgress((prev) => reflectFinalProgress(prev, data.pipeline_steps, data.timings_ms));
      }
    } catch (e) {
      if (e?.name === "AbortError") {
        // user cancelled
        return;
      }
      setError(e.message || String(e));
      setErrorStatus(e?.status);
      setProgress((prev) =>
        reduceProgressEvent(prev, {
          stage: "error",
          status: "error",
          message: e.message || "Failed",
          percent: null,
          detail: null,
          elapsed_ms: 0,
        })
      );
    } finally {
      setLoading(false);
      abortRef.current = null;
      closeEventSource();
    }
  }

  const idle = !loading && !error && !result;
  const hint = errorHint(errorStatus);

  // Headings: h2 results-heading is what we focus on result. We add the ref
  // to the FunctionList's heading by passing a callback ref.
  const setResultsHeading = useCallback((node) => {
    resultsHeadingRef.current = node;
  }, []);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <span className="logo" aria-hidden="true">
            <LogoIcon size={18} />
          </span>
          <span className="brand">Code Locator</span>
          <span className="topbar-tag">Function ranking</span>
          <CachePanel />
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
          <PrForm
            onSubmit={handleSubmit}
            loading={loading}
            initialTopK={topK}
            initialIncludeModelText={showModelText}
          />
        </section>

        {loading && (
          <ProgressChecklist
            steps={progress.steps}
            done={progress.done}
            error={progress.error}
            onCancel={cancelInFlight}
          />
        )}

        {error && (
          <div className="alert" role="alert">
            <AlertIcon size={18} />
            <div>
              <p className="alert-title">Could not analyze this pull request</p>
              <p className="alert-text">{error}</p>
              {hint && <p className="alert-text">{hint}</p>}
              <div className="alert-row">
                {lastRequest && (
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => handleSubmit(lastRequest.prUrl, { topK: lastRequest.topK, includeModelText: lastRequest.includeModelText })}
                  >
                    Retry
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {result && (
          <div className="results-wrap">
            <PrSummary
              pr={result.pull_request}
              stats={result.stats}
              cached={result.cached}
              query={result.query}
              queryPrefix={result.query?.prefix}
              modelInfo={result.model_info}
            />
            <PipelineBreakdown response={result} />
            <ScoreDistribution functions={result.functions} serverDist={result.score_distribution} topK={result.stats?.function_count ? topK : null} />
            <GroundTruthCard groundTruth={result.ground_truth} />
            <FunctionList
              functions={result.functions}
              total={result.stats.function_count}
              model={result.model}
              topK={topK}
              onChangeTopK={(k) => {
                setTopK(k);
                if (lastRequest) {
                  handleSubmit(lastRequest.prUrl, {
                    topK: k,
                    includeModelText: lastRequest.includeModelText,
                  });
                }
              }}
              showModelText={showModelText}
              groundTruthAvailable={Boolean(result.ground_truth && result.ground_truth.status === "available")}
              resultsHeadingRef={setResultsHeading}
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
