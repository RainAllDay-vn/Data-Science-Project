// Tests for the api.js helpers (request_id generation, progress URL builder,
// cache endpoints, error preservation). The actual fetch() calls are exercised
// via a small `globalThis.fetch` stub so we don't need a real backend.

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  generateRequestId,
  progressUrlFor,
  getFunctions,
  getCacheInfo,
  clearCache,
} from "../api.js";

function installFetch(impl) {
  globalThis.fetch = impl;
}

function restoreFetch() {
  delete globalThis.fetch;
}

// ---------- request id ----------

test("generateRequestId returns a non-empty string", () => {
  const id = generateRequestId();
  assert.equal(typeof id, "string");
  assert.ok(id.length > 0);
});

test("generateRequestId returns a UUID-shaped value when crypto.randomUUID exists", () => {
  // Node 16+ has crypto.randomUUID; just check it's 36 chars with dashes.
  const id = generateRequestId();
  assert.equal(id.length, 36);
  assert.equal(id.split("-").length, 5);
});

// ---------- progress URL ----------

test("progressUrlFor builds the SSE URL for a given request id", () => {
  assert.equal(progressUrlFor("abc-123"), "/api/progress/abc-123");
  // Special characters are percent-encoded so the EventSource can parse them
  assert.equal(progressUrlFor("a/b c"), "/api/progress/a%2Fb%20c");
});

// ---------- getFunctions: error preservation ----------

test("getFunctions throws an Error with err.status preserved on non-2xx", async () => {
  installFetch(async () => ({
    ok: false,
    status: 401,
    json: async () => ({ detail: "GitHub token required" }),
  }));
  await assert.rejects(
    getFunctions("https://github.com/a/b/pull/1"),
    (err) => {
      assert.ok(err instanceof Error);
      assert.equal(err.status, 401);
      assert.match(err.message, /GitHub token required/);
      return true;
    }
  );
  restoreFetch();
});

test("getFunctions throws on 429 with a clear message", async () => {
  installFetch(async () => ({
    ok: false,
    status: 429,
    json: async () => ({ detail: "Rate limit reached" }),
  }));
  await assert.rejects(
    getFunctions("https://github.com/a/b/pull/1"),
    (err) => {
      assert.equal(err.status, 429);
      assert.match(err.message, /Rate limit/);
      return true;
    }
  );
  restoreFetch();
});

test("getFunctions throws when the response body is not valid JSON", async () => {
  installFetch(async () => ({
    ok: false,
    status: 500,
    json: async () => {
      throw new SyntaxError("Unexpected token");
    },
  }));
  await assert.rejects(
    getFunctions("https://github.com/a/b/pull/1"),
    (err) => {
      assert.equal(err.status, 500);
      assert.match(err.message, /Server error/);
      return true;
    }
  );
  restoreFetch();
});

test("getFunctions throws a friendly error when fetch itself fails (network down)", async () => {
  installFetch(async () => {
    throw new TypeError("Failed to fetch");
  });
  await assert.rejects(
    getFunctions("https://github.com/a/b/pull/1"),
    (err) => {
      assert.equal(err.status, undefined);
      assert.match(err.message, /could not reach|backend/i);
      return true;
    }
  );
  restoreFetch();
});

test("getFunctions forwards include_model_text, top_k and request_id in the POST body", async () => {
  let seen;
  installFetch(async (_url, init) => {
    seen = init;
    return {
      ok: true,
      status: 200,
      json: async () => ({ functions: [], stats: {}, pull_request: {} }),
    };
  });
  await getFunctions("https://github.com/a/b/pull/1", {
    includeModelText: true,
    topK: 25,
    requestId: "req-1",
  });
  const body = JSON.parse(seen.body);
  assert.equal(body.pr_url, "https://github.com/a/b/pull/1");
  assert.equal(body.include_model_text, true);
  assert.equal(body.top_k, 25);
  assert.equal(body.request_id, "req-1");
  restoreFetch();
});

// ---------- cache endpoints ----------

test("getCacheInfo returns the parsed JSON payload", async () => {
  installFetch(async () => ({
    ok: true,
    status: 200,
    json: async () => ({
      entries: [{ owner: "a", repo: "b", sha: "c", version: 2, has_functions: true, embedding_models: ["m"], size_bytes: 100 }],
      total_bytes: 100,
      entry_count: 1,
    }),
  }));
  const info = await getCacheInfo();
  assert.equal(info.entry_count, 1);
  assert.equal(info.entries[0].owner, "a");
  restoreFetch();
});

test("getCacheInfo throws with err.status on failure", async () => {
  installFetch(async () => ({
    ok: false,
    status: 503,
    json: async () => ({ detail: "Cache directory unavailable" }),
  }));
  await assert.rejects(getCacheInfo(), (err) => err.status === 503);
  restoreFetch();
});

test("clearCache requires confirm=true (refuses without it)", async () => {
  let called = false;
  installFetch(async () => {
    called = true;
    return { ok: true, status: 200, json: async () => ({ status: "cleared" }) };
  });
  await assert.rejects(
    clearCache("all"),
    /confirm/i,
  );
  assert.equal(called, false, "fetch must NOT be called when confirm is missing");
  restoreFetch();
});

test("clearCache sends DELETE with target and confirm=true", async () => {
  let seen;
  installFetch(async (_url, init) => {
    seen = { url: _url, init };
    return {
      ok: true,
      status: 200,
      json: async () => ({
        status: "cleared",
        target: "embeddings",
        deleted_files: 3,
        freed_bytes: 4096,
      }),
    };
  });
  const out = await clearCache("embeddings", { confirm: true });
  assert.equal(out.status, "cleared");
  assert.equal(out.target, "embeddings");
  assert.equal(seen.init.method, "DELETE");
  const url = new URL(seen.url, "http://x");
  assert.equal(url.searchParams.get("target"), "embeddings");
  assert.equal(url.searchParams.get("confirm"), "true");
  restoreFetch();
});
