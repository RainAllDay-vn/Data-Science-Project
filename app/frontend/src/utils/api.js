// All communication with the backend lives here.
// The response format is defined in app/backend/app/models.py.

// ---------- request id ----------
//
// crypto.randomUUID() is in every modern browser and in Node 19+, but we keep
// a tiny Math.random-based fallback so the frontend still works on very old
// engines. The fallback isn't cryptographically random — that's fine, the id
// is just an SSE correlation token.

export function generateRequestId() {
  try {
    if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
      return crypto.randomUUID();
    }
  } catch {
    // fall through
  }
  // RFC 4122 v4-ish fallback
  const hex = (n) => Math.floor(Math.random() * n).toString(16);
  return (
    hex(0x100000000).padStart(8, "0") +
    "-" +
    hex(0x10000).padStart(4, "0") +
    "-4" +
    hex(0x10000).padStart(3, "0") +
    "-a" +
    hex(0x10000).padStart(3, "0") +
    "-" +
    hex(0x1000000000000).padStart(12, "0")
  );
}

/** Build the SSE URL the EventSource should connect to. */
export function progressUrlFor(requestId) {
  return `/api/progress/${encodeURIComponent(requestId)}`;
}

/**
 * Internal helper: turn a non-2xx Response into a thrown Error that carries
 * the status code and a human message, even if the body is not JSON.
 */
async function readError(res) {
  const err = new Error(`Server error (${res.status})`);
  err.status = res.status;
  try {
    const data = await res.json();
    if (data && typeof data.detail === "string") {
      err.message = data.detail;
    } else if (data && typeof data.detail === "object" && data.detail?.message) {
      err.message = String(data.detail.message);
    }
  } catch {
    // body was not JSON; keep the default "Server error (...)" message
  }
  return err;
}

// ---------- POST /api/functions ----------

/**
 * Ask the backend to fetch a PR, find functions, rank them.
 *
 * @param {string} prUrl
 * @param {{includeModelText?:boolean, topK?:number, requestId?:string, signal?:AbortSignal}} [opts]
 * @returns {Promise<object>}
 */
export async function getFunctions(prUrl, opts = {}) {
  const body = { pr_url: prUrl };
  if (opts.includeModelText) body.include_model_text = true;
  if (typeof opts.topK === "number" && opts.topK > 0) body.top_k = opts.topK;
  if (opts.requestId) body.request_id = opts.requestId;
  let res;
  try {
    res = await fetch("/api/functions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: opts.signal,
    });
  } catch (e) {
    if (e?.name === "AbortError") throw e;
    const err = new Error("Could not reach the backend. Is it running on port 8000?");
    err.cause = e;
    throw err;
  }
  if (!res.ok) throw await readError(res);
  return await res.json();
}

// ---------- GET /api/cache ----------

/**
 * @returns {Promise<{entries:Array<object>,total_bytes:number,entry_count:number}>}
 */
export async function getCacheInfo() {
  let res;
  try {
    res = await fetch("/api/cache", { method: "GET" });
  } catch (e) {
    const err = new Error("Could not reach the backend to read cache info.");
    err.cause = e;
    throw err;
  }
  if (!res.ok) throw await readError(res);
  return await res.json();
}

// ---------- DELETE /api/cache ----------

const ALLOWED_TARGETS = new Set(["all", "functions", "embeddings"]);

/**
 * Clear cached functions and/or embeddings. Refuses to run without an
 * explicit confirm:true opt-in, so accidental double-clicks can't wipe data.
 *
 * @param {"all"|"functions"|"embeddings"} target
 * @param {{confirm?:boolean}} [opts]
 */
export async function clearCache(target, opts = {}) {
  if (!ALLOWED_TARGETS.has(target)) {
    throw new Error(`Unknown cache target: ${target}`);
  }
  if (!opts.confirm) {
    throw new Error("Refusing to clear cache without confirm=true");
  }
  const url = `/api/cache?target=${encodeURIComponent(target)}&confirm=true`;
  let res;
  try {
    res = await fetch(url, { method: "DELETE" });
  } catch (e) {
    const err = new Error("Could not reach the backend to clear cache.");
    err.cause = e;
    throw err;
  }
  if (!res.ok) throw await readError(res);
  return await res.json();
}
