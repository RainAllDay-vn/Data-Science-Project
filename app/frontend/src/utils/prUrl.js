// Helpers around GitHub pull request URLs.
//
// Used by:
//   - PrForm input validation (PR_URL_RE is shared with the form's regex)
//   - Recent-searches chips (formatPrLabel, canonicalPrUrl)
//
// We don't import from app/frontend/src/components/PrForm.jsx because this
// file is pure logic and has its own tests.

export const PR_URL_RE = /^https?:\/\/(?:www\.)?github\.com\/([\w.-]+)\/([\w.-]+)\/pull\/(\d+)(?:[/?#].*)?$/i;

/**
 * Parse a PR URL into {owner, repo, number}. Returns null when the URL is not a
 * GitHub PR link. Used by the recent-searches chips to render "owner/repo#N".
 *
 * @param {string|null|undefined} input
 * @returns {{owner:string, repo:string, number:number}|null}
 */
export function parsePrUrl(input) {
  if (typeof input !== "string") return null;
  const trimmed = input.trim();
  if (!trimmed) return null;
  const m = PR_URL_RE.exec(trimmed);
  if (!m) return null;
  return { owner: m[1], repo: m[2], number: Number(m[3]) };
}

/**
 * Build a chip label like "owner/repo#123".
 * Accepts either a parsed {owner, repo, number} object or a raw URL string.
 *
 * @param {string|{owner:string, repo:string, number:number}|null|undefined} input
 * @returns {string}
 */
export function formatPrLabel(input) {
  if (input == null) return "";
  if (typeof input === "string") {
    const parsed = parsePrUrl(input);
    return parsed ? `${parsed.owner}/${parsed.repo}#${parsed.number}` : input;
  }
  if (typeof input === "object" && input.owner && input.repo && input.number) {
    return `${input.owner}/${input.repo}#${input.number}`;
  }
  return "";
}

/**
 * Reduce a PR URL to its canonical form: no fragment, no query string, no
 * trailing paths (/files, /commits, ...). Used so the same PR entered via
 * different links counts as one entry in recent-searches.
 *
 * @param {string|null|undefined} input
 * @returns {string}
 */
export function canonicalPrUrl(input) {
  if (typeof input !== "string") return "";
  const trimmed = input.trim();
  if (!trimmed) return "";
  const parsed = parsePrUrl(trimmed);
  if (!parsed) return trimmed;
  // Always normalise the scheme to lowercase https for storage.
  return `https://github.com/${parsed.owner}/${parsed.repo}/pull/${parsed.number}`;
}
