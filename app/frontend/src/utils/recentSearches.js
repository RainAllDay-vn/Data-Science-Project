// Persistent recent-searches helper.
//
// The frontend shows the last 6 successful PR URLs as quick-click chips below
// the URL input. The list survives page reloads via localStorage under the
// "recent-pr-searches" key.
//
// Design rules (all enforced by tests in __tests__/recentSearches.test.js):
//   - At most RECENT_LIMIT entries (6).
//   - Re-searching an existing URL moves it back to the front, with refreshed
//     title/timestamp, instead of duplicating it.
//   - Stored entries are filtered on read so a future schema change (or a user
//     tampering with localStorage) can't crash the UI.
//   - Every public function tolerates localStorage being unavailable.

import { canonicalPrUrl, formatPrLabel, parsePrUrl } from "./prUrl.js";

export const STORAGE_KEY = "recent-pr-searches";
export const RECENT_LIMIT = 6;

/**
 * @typedef {Object} RecentEntry
 * @property {string} url       Canonical PR URL (https://github.com/o/r/pull/N).
 * @property {string} label     Human-readable label, "o/r#N".
 * @property {string} title     PR title at the moment of search.
 * @property {number} ts        Unix ms when the entry was last refreshed.
 */

function safeRead() {
  try {
    const raw = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function safeWrite(list) {
  try {
    globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(list));
  } catch {
    // Storage may be blocked or full; the in-memory copy still works for this visit.
  }
}

function isValidEntry(e) {
  if (!e || typeof e !== "object") return false;
  if (typeof e.url !== "string" || !parsePrUrl(e.url)) return false;
  if (typeof e.title !== "string") return false;
  if (typeof e.ts !== "number" || !Number.isFinite(e.ts)) return false;
  return true;
}

/**
 * Read the persisted list, drop malformed entries, normalise URLs.
 * Always returns a usable array — never throws.
 *
 * @returns {RecentEntry[]}
 */
export function loadRecentSearches() {
  const raw = safeRead();
  const cleaned = [];
  for (const e of raw) {
    if (!isValidEntry(e)) continue;
    const canonical = canonicalPrUrl(e.url) || e.url;
    cleaned.push({
      url: canonical,
      label: formatPrLabel(canonical),
      title: e.title,
      ts: e.ts,
    });
  }
  // Most recent first
  cleaned.sort((a, b) => b.ts - a.ts);
  return cleaned;
}

/**
 * Add (or refresh) an entry at the front of the list, cap at RECENT_LIMIT,
 * persist, and return the new list.
 *
 * @param {{url:string, title?:string}} input
 * @returns {RecentEntry[]}
 */
export function pushRecentSearch(input) {
  const canonical = canonicalPrUrl(input?.url ?? "");
  if (!canonical) return loadRecentSearches();
  const title = typeof input?.title === "string" ? input.title : "";
  const list = loadRecentSearches().filter((e) => e.url !== canonical);
  list.unshift({ url: canonical, label: formatPrLabel(canonical), title, ts: Date.now() });
  const trimmed = list.slice(0, RECENT_LIMIT);
  safeWrite(trimmed);
  return trimmed;
}

/** Remove all entries. */
export function clearRecentSearches() {
  try {
    globalThis.localStorage?.removeItem(STORAGE_KEY);
  } catch {
    // Storage may be blocked; in-memory list will still disappear for this visit
    // because we no longer write it back after this call.
  }
}
