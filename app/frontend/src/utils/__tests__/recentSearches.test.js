// Tests for the recent-searches localStorage helper.
//
// The frontend shows the last 6 successful PR URLs as quick-click chips below
// the URL input. We:
//   - cap at 6 entries
//   - move a URL back to the front when it is searched again
//   - drop entries whose stored payload is malformed (old shape, NaN, etc.)
//   - tolerate storage being unavailable (private mode, quota exceeded)

import { test } from "node:test";
import assert from "node:assert/strict";

import {
  loadRecentSearches,
  pushRecentSearch,
  clearRecentSearches,
  RECENT_LIMIT,
} from "../recentSearches.js";

// In-memory localStorage shim so we don't depend on a real browser. We let each
// test install its own via `setStorage`, and provide a default that simulates
// "no storage available" by throwing on access — but that path is covered too.

function makeStorage(initial = null) {
  let data = initial;
  return {
    getItem: () => data,
    setItem: (_k, v) => {
      data = String(v);
    },
    removeItem: () => {
      data = null;
    },
  };
}

function setStorage(s) {
  globalThis.localStorage = s;
}

test("loadRecentSearches returns [] when storage is empty or unavailable", () => {
  setStorage(makeStorage(null));
  assert.deepEqual(loadRecentSearches(), []);

  // Unavailable storage (e.g. quota exceeded in private mode)
  setStorage({
    getItem: () => {
      throw new Error("blocked");
    },
    setItem: () => {},
    removeItem: () => {},
  });
  assert.deepEqual(loadRecentSearches(), []);
});

test("pushRecentSearch stores the URL and renders label / title / ts", () => {
  setStorage(makeStorage());
  const saved = pushRecentSearch({
    url: "https://github.com/psf/requests/pull/6767",
    title: "Fix retry backoff",
  });
  assert.equal(saved.length, 1);
  assert.equal(saved[0].url, "https://github.com/psf/requests/pull/6767");
  assert.equal(saved[0].label, "psf/requests#6767");
  assert.equal(saved[0].title, "Fix retry backoff");
  assert.equal(typeof saved[0].ts, "number");
  assert.ok(saved[0].ts > 0);
});

test("pushRecentSearch moves a duplicate URL back to the front (no duplicates)", () => {
  setStorage(makeStorage());
  pushRecentSearch({ url: "https://github.com/a/b/pull/1", title: "first" });
  pushRecentSearch({ url: "https://github.com/a/b/pull/2", title: "second" });
  pushRecentSearch({ url: "https://github.com/a/b/pull/3", title: "third" });
  let list = pushRecentSearch({ url: "https://github.com/a/b/pull/1", title: "first again" });
  assert.equal(list.length, 3);
  assert.equal(list[0].url, "https://github.com/a/b/pull/1");
  assert.equal(list[0].title, "first again");
  // order is preserved for the rest
  assert.deepEqual(
    list.map((e) => e.url),
    [
      "https://github.com/a/b/pull/1",
      "https://github.com/a/b/pull/3",
      "https://github.com/a/b/pull/2",
    ]
  );
});

test(`pushRecentSearch caps history at RECENT_LIMIT (${6}) entries`, () => {
  setStorage(makeStorage());
  for (let i = 0; i < 10; i++) {
    pushRecentSearch({ url: `https://github.com/a/b/pull/${i}`, title: `t${i}` });
  }
  const list = loadRecentSearches();
  assert.equal(list.length, RECENT_LIMIT);
  // The newest entries are kept (most recent first)
  assert.equal(list[0].url, "https://github.com/a/b/pull/9");
  assert.equal(list[RECENT_LIMIT - 1].url, `https://github.com/a/b/pull/${10 - RECENT_LIMIT}`);
});

test("loadRecentSearches drops malformed entries silently", () => {
  setStorage(
    makeStorage(
      JSON.stringify([
        { url: "https://github.com/a/b/pull/1", title: "ok", ts: 1 }, // ok
        { url: "not a url", title: "bad", ts: 2 }, // bad URL
        null, // not an object
        { title: "no url" }, // missing url
        { url: "https://github.com/a/b/pull/2", title: "ok2", ts: 3 }, // ok
      ])
    )
  );
  const list = loadRecentSearches();
  // The two valid entries must survive, in most-recent-first order.
  assert.deepEqual(
    list.map((e) => e.url),
    ["https://github.com/a/b/pull/2", "https://github.com/a/b/pull/1"]
  );
});

test("clearRecentSearches removes all entries", () => {
  setStorage(makeStorage());
  pushRecentSearch({ url: "https://github.com/a/b/pull/1", title: "t" });
  pushRecentSearch({ url: "https://github.com/a/b/pull/2", title: "t2" });
  clearRecentSearches();
  assert.deepEqual(loadRecentSearches(), []);
});

test("pushRecentSearch is a no-op when storage throws", () => {
  setStorage({
    getItem: () => null,
    setItem: () => {
      throw new Error("quota");
    },
    removeItem: () => {},
  });
  const out = pushRecentSearch({ url: "https://github.com/a/b/pull/1", title: "t" });
  // Function must still return a sensible list (the in-memory copy we tried to store).
  assert.equal(out.length, 1);
});
