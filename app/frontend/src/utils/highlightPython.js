// A tiny, dependency-free Python tokenizer used by the FunctionItem code viewer.
//
// `tokenizePython(source)` returns an array of {type, text} tokens. The renderer
// turns each token into a <span class="hl-{type}">...</span>. We never produce
// HTML, so React's normal escaping protects us from injection.
//
// Token types:
//   - keyword:   Python reserved words (def, class, if, return, ...)
//   - string:    single/double/triple-quoted strings (with escapes handled)
//   - comment:   '# ...' to end of line
//   - number:    integer / float literals (incl. .25, 1.)
//   - decorator: @something (possibly with a parenthesised argument list)
//   - def:       identifier that appears right after `def`
//   - class:     identifier that appears right after `class`
//   - builtin:   True / False / None / len / print / range / ... (limited set)
//   - plain:     everything else (whitespace, identifiers, punctuation, etc.)
//
// The output preserves the exact original source: tokens concatenated equal the input.

const KEYWORDS = new Set([
  "False", "None", "True", "and", "as", "assert", "async", "await", "break",
  "class", "continue", "def", "del", "elif", "else", "except", "finally", "for",
  "from", "global", "if", "import", "in", "is", "lambda", "nonlocal", "not",
  "or", "pass", "raise", "return", "try", "while", "with", "yield", "match",
  "case",
]);

const BUILTINS = new Set([
  "abs", "all", "any", "bool", "bytearray", "bytes", "callable", "chr", "complex",
  "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset",
  "hasattr", "hash", "hex", "id", "input", "int", "isinstance", "issubclass",
  "iter", "len", "list", "map", "max", "min", "next", "object", "oct", "open",
  "ord", "pow", "print", "property", "range", "repr", "reversed", "round",
  "set", "setattr", "slice", "sorted", "staticmethod", "str", "sum", "super",
  "tuple", "type", "vars", "zip", "__import__",
]);

const IDENT_START = /[A-Za-z_]/;
const IDENT_CONT = /[A-Za-z0-9_]/;

/**
 * Tokenize a Python source string.
 * @param {string} source
 * @returns {Array<{type: string, text: string}>}
 */
export function tokenizePython(source) {
  const tokens = [];
  const n = source.length;
  let i = 0;
  let buf = "";

  const flush = (type) => {
    if (!buf) return;
    tokens.push({ type, text: buf });
    buf = "";
  };

  while (i < n) {
    const ch = source[i];
    const next = source[i + 1];

    // ----- line comment -----
    if (ch === "#") {
      flush("plain");
      let j = i;
      while (j < n && source[j] !== "\n") j++;
      buf = source.slice(i, j);
      flush("comment");
      i = j;
      continue;
    }

    // ----- decorator -----
    // `@name(...)` at the start of a logical line (after whitespace)
    if (ch === "@" && (i === 0 || /[\s(,:;{}\[\]]/.test(source[i - 1]) || source[i - 1] === "\n")) {
      flush("plain");
      let j = i + 1;
      // consume dotted name
      while (j < n && (IDENT_CONT.test(source[j]) || source[j] === ".")) j++;
      // optional parenthesised argument list, balancing parens
      if (source[j] === "(") {
        let depth = 0;
        while (j < n) {
          if (source[j] === "(") depth++;
          else if (source[j] === ")") {
            depth--;
            if (depth === 0) {
              j++;
              break;
            }
          } else if (source[j] === '"' || source[j] === "'") {
            // skip strings inside the decorator args so we don't trip on them
            j = skipString(source, j) + 1;
            continue;
          }
          j++;
        }
      }
      buf = source.slice(i, j);
      flush("decorator");
      i = j;
      continue;
    }

    // ----- triple-quoted strings -----
    if ((ch === '"' || ch === "'") && next === ch && source[i + 2] === ch) {
      flush("plain");
      const quote = ch + ch + ch;
      let j = i + 3;
      while (j < n) {
        if (source[j] === "\\") {
          j += 2;
          continue;
        }
        if (source.slice(j, j + 3) === quote) {
          j += 3;
          break;
        }
        j++;
      }
      buf = source.slice(i, j);
      flush("string");
      i = j;
      continue;
    }

    // ----- single-line strings (handle backslash escapes) -----
    if (ch === '"' || ch === "'") {
      flush("plain");
      const quote = ch;
      let j = i + 1;
      while (j < n && source[j] !== quote && source[j] !== "\n") {
        if (source[j] === "\\" && j + 1 < n) j += 2;
        else j++;
      }
      if (source[j] === quote) j++;
      buf = source.slice(i, j);
      flush("string");
      i = j;
      continue;
    }

    // ----- numbers (very small subset: digits and optional dot, including leading/trailing dot) -----
    if (
      /[0-9]/.test(ch) ||
      (ch === "." && next && /[0-9]/.test(next) && (i === 0 || !IDENT_CONT.test(source[i - 1])))
    ) {
      flush("plain");
      let j = i;
      while (j < n && /[0-9]/.test(source[j])) j++;
      if (source[j] === "." && /[0-9]/.test(source[j + 1])) {
        j++;
        while (j < n && /[0-9]/.test(source[j])) j++;
      }
      // optional exponent
      if (source[j] === "e" || source[j] === "E") {
        j++;
        if (source[j] === "+" || source[j] === "-") j++;
        while (j < n && /[0-9]/.test(source[j])) j++;
      }
      buf = source.slice(i, j);
      flush("number");
      i = j;
      continue;
    }

    // ----- identifiers (keywords, defs, classes, builtins) -----
    if (IDENT_START.test(ch)) {
      let j = i + 1;
      while (j < n && IDENT_CONT.test(source[j])) j++;
      const word = source.slice(i, j);
      // what's the previous non-space token?
      const prev = previousMeaningfulToken(tokens, buf);
      if (prev === "def" && !KEYWORDS.has(word)) {
        flush("plain");
        buf = word;
        flush("def");
      } else if (prev === "class" && !KEYWORDS.has(word)) {
        flush("plain");
        buf = word;
        flush("class");
      } else if (KEYWORDS.has(word)) {
        flush("plain");
        buf = word;
        flush("keyword");
      } else if (BUILTINS.has(word)) {
        flush("plain");
        buf = word;
        flush("builtin");
      } else {
        buf += word;
      }
      i = j;
      continue;
    }

    // ----- everything else accumulates into the current "plain" token -----
    buf += ch;
    i++;
  }

  flush("plain");
  return tokens;
}

/**
 * Advance past the string starting at `start` (which must point at a quote char).
 * Returns the index of the closing quote (without consuming it), so callers can
 * do `j = skipString(source, j) + 1` to step past it.
 */
function skipString(source, start) {
  const ch = source[start];
  // triple-quoted
  if (source[start + 1] === ch && source[start + 2] === ch) {
    const triple = ch + ch + ch;
    let j = start + 3;
    while (j < source.length) {
      if (source[j] === "\\") {
        j += 2;
        continue;
      }
      if (source.slice(j, j + 3) === triple) {
        return j + 2;
      }
      j++;
    }
    return source.length - 1;
  }
  let j = start + 1;
  while (j < source.length && source[j] !== ch && source[j] !== "\n") {
    if (source[j] === "\\" && j + 1 < source.length) j += 2;
    else j++;
  }
  return j; // closing quote position (or newline)
}

/**
 * Look back through the emitted tokens and the in-progress plain buffer to find
 * the last meaningful token "type" — used so `def foo` makes `foo` a `def` token.
 */
function previousMeaningfulToken(tokens, pendingBuf) {
  // anything pending in `buf` is plain; only the prior emitted tokens matter.
  for (let k = tokens.length - 1; k >= 0; k--) {
    const t = tokens[k];
    if (t.type === "plain") {
      // the last non-whitespace char of plain determines if it's a punctuation marker
      const trimmed = t.text.replace(/\s+$/, "");
      if (!trimmed) continue;
      const last = trimmed[trimmed.length - 1];
      if ("(\n:=,;{[" .includes(last) || last === "\\") return "plain";
      // identifier-like plain text? could be a partial name; ignore.
      if (IDENT_CONT.test(last)) continue;
      return "plain";
    }
    if (t.type === "keyword") {
      return t.text; // 'def' or 'class'
    }
    return t.type;
  }
  return null;
}
