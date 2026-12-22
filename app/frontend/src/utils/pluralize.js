// Tiny singular/plural helper.
//
// Keeps the wording consistent everywhere we render a count + noun
// ("1 entry" vs "2 entries"). Uses the English rule of appending "s"
// unless `singular` / `plural` are explicitly provided.
//
// Examples:
//   pluralize(1, "entry")            -> "entry"
//   pluralize(2, "entry")            -> "entries"
//   pluralize(1, "match", "matches") -> "match"
//   pluralize(2, "match", "matches") -> "matches"

/**
 * @param {number} n
 * @param {string} singular  Noun in singular form (used when n === 1).
 * @param {string} [plural]  Optional explicit plural form.
 * @returns {string}
 */
export function pluralize(n, singular, plural) {
  const isOne = Number(n) === 1;
  return isOne ? singular : (plural ?? `${singular}s`);
}
