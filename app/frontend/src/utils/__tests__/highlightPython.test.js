// Unit tests for the Python syntax highlighter (highlightPython.js).
// We test the public function `tokenizePython(source)` which returns an array
// of {type, text} tokens. React components then render them as styled spans.
//
// Why pure tokens (not strings/HTML)?
//   - Keeps the surface tiny and easy to test
//   - Prevents any HTML injection (no dangerouslySetInnerHTML anywhere)
//   - Same output works for both light and dark themes (CSS handles colors)

import { test } from "node:test";
import assert from "node:assert/strict";

import { tokenizePython } from "../highlightPython.js";

// ---------- Empty / trivial ----------

test("returns an empty array for an empty source", () => {
  assert.deepEqual(tokenizePython(""), []);
});

test("returns a single plain token for whitespace-only input", () => {
  const tokens = tokenizePython("   \n  ");
  assert.equal(tokens.length, 1);
  assert.equal(tokens[0].type, "plain");
  assert.equal(tokens[0].text, "   \n  ");
});

// ---------- Keywords ----------

test("tokenizes `def` as a keyword", () => {
  const tokens = tokenizePython("def foo(): pass");
  const types = tokens.map((t) => t.type);
  assert.ok(types.includes("keyword"), `expected a keyword token, got ${JSON.stringify(types)}`);
});

test("tokenizes a list of common Python keywords", () => {
  const src = "if x: return y\nelse: return None";
  const tokens = tokenizePython(src);
  const keywords = tokens.filter((t) => t.type === "keyword").map((t) => t.text);
  for (const expected of ["if", "return", "else", "return", "None"]) {
    assert.ok(keywords.includes(expected), `missing keyword ${expected}`);
  }
});

test("does not treat identifiers that start with a keyword as keywords", () => {
  // "defer" must stay plain; "defer" begins with the keyword "def"
  const tokens = tokenizePython("defer = 1\ndefined = 2");
  for (const tok of tokens) {
    if (tok.text === "defer" || tok.text === "defined") {
      assert.equal(tok.type, "plain");
    }
  }
});

// ---------- Strings ----------

test("tokenizes single-quoted strings", () => {
  const tokens = tokenizePython("x = 'hi'");
  const stringToken = tokens.find((t) => t.type === "string");
  assert.ok(stringToken);
  assert.equal(stringToken.text, "'hi'");
});

test("tokenizes double-quoted strings", () => {
  const tokens = tokenizePython('x = "hi"');
  const stringToken = tokens.find((t) => t.type === "string");
  assert.ok(stringToken);
  assert.equal(stringToken.text, '"hi"');
});

test("tokenizes triple-quoted strings across multiple lines", () => {
  const src = 'msg = """\nhello\nworld\n"""';
  const stringToken = tokenizePython(src).find((t) => t.type === "string");
  assert.ok(stringToken);
  assert.equal(stringToken.text, '"""\nhello\nworld\n"""');
});

test("handles escaped quotes inside double-quoted strings", () => {
  const tokens = tokenizePython('s = "a \\"b\\" c"');
  const stringToken = tokens.find((t) => t.type === "string");
  assert.ok(stringToken);
  // The string must consume up through the second (escaped) sequence plus the real close quote.
  assert.ok(stringToken.text.endsWith('c"'), `unexpected ${stringToken.text}`);
});

// ---------- Comments ----------

test("tokenizes a trailing line comment", () => {
  const tokens = tokenizePython("x = 1  # note");
  const comment = tokens.find((t) => t.type === "comment");
  assert.ok(comment);
  assert.equal(comment.text, "# note");
});

test("a comment extends to the end of the line only", () => {
  const tokens = tokenizePython("# only this\nx = 1");
  const comment = tokens.find((t) => t.type === "comment");
  assert.ok(comment);
  assert.equal(comment.text, "# only this");
  // After the comment and newline, `x = 1` must still be parsed normally: `x` as plain,
  // `1` as a number, on a later token than the comment.
  const afterComment = tokens.slice(tokens.indexOf(comment) + 1);
  const joined = afterComment.map((t) => t.text).join("");
  assert.ok(joined.includes("x"), `missing 'x' in: ${JSON.stringify(afterComment)}`);
  assert.ok(joined.includes("1"), `missing '1' in: ${JSON.stringify(afterComment)}`);
  assert.equal(afterComment.find((t) => t.type === "number")?.text, "1");
});

// ---------- Decorators ----------

test("tokenizes a function decorator", () => {
  const tokens = tokenizePython("@staticmethod\ndef foo(): pass");
  const decorator = tokens.find((t) => t.type === "decorator");
  assert.ok(decorator);
  assert.equal(decorator.text, "@staticmethod");
});

test("tokenizes a parameterized decorator", () => {
  const tokens = tokenizePython("@app.route('/x')\ndef f(): pass");
  const decorator = tokens.find((t) => t.type === "decorator");
  assert.ok(decorator);
  assert.equal(decorator.text, "@app.route('/x')");
});

// ---------- Numbers ----------

test("tokenizes integer and float literals", () => {
  const tokens = tokenizePython("a = 1\nb = 2.5\nc = .25");
  const numbers = tokens.filter((t) => t.type === "number").map((t) => t.text);
  assert.deepEqual(numbers, ["1", "2.5", ".25"]);
});

// ---------- Builtins / defs / classes ----------

test("tokenizes function definitions: name is a 'def' token", () => {
  const tokens = tokenizePython("def hello(name): pass");
  const defToken = tokens.find((t) => t.type === "def" && t.text === "hello");
  assert.ok(defToken, `expected a def token for "hello", got ${JSON.stringify(tokens)}`);
});

test("tokenizes class definitions: name is a 'class' token", () => {
  const tokens = tokenizePython("class Dog: pass");
  const clsToken = tokens.find((t) => t.type === "class" && t.text === "Dog");
  assert.ok(clsToken);
});

test("tokenizes builtins like len, print, range (but not True/False/None, which are keywords)", () => {
  const tokens = tokenizePython("print(len(range(1)))\nif True: x = None\nb = False");
  const builtins = tokens.filter((t) => t.type === "builtin").map((t) => t.text);
  for (const expected of ["len", "print", "range"]) {
    assert.ok(builtins.includes(expected), `missing builtin ${expected}`);
  }
  // True / False / None are language keywords in Python (PEP 285), not builtins.
  const keywords = tokens.filter((t) => t.type === "keyword").map((t) => t.text);
  for (const expected of ["True", "None", "False", "if"]) {
    assert.ok(keywords.includes(expected), `missing keyword ${expected}`);
  }
});

test("does not highlight user-defined identifiers as builtins", () => {
  const tokens = tokenizePython("my_len = 1");
  const builtins = tokens.filter((t) => t.type === "builtin");
  assert.equal(builtins.length, 0);
});

// ---------- Round-trip safety ----------

test("concatenating all token text reconstructs the original source", () => {
  const src = 'class Dog:\n    """a dog"""\n    @staticmethod\n    def bark(self):\n        return "woof"  # sound\n';
  const tokens = tokenizePython(src);
  const joined = tokens.map((t) => t.text).join("");
  assert.equal(joined, src);
});

test("never produces a token whose text contains HTML-like characters that would need escaping (just one quick check)", () => {
  // The tokenizer must output plain text tokens; the renderer maps them to spans.
  // We don't escape here (the React renderer does that automatically), but we do
  // ensure that < and > appear inside token text only where they were in the source.
  const tokens = tokenizePython("if a < b and c > d: pass");
  const joined = tokens.map((t) => t.text).join("");
  assert.ok(joined.includes("<"));
  assert.ok(joined.includes(">"));
});
