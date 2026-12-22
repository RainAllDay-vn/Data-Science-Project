// Tests for the client-side filter helpers used by the FunctionList toolbar.

import { test } from "node:test";
import assert from "node:assert/strict";

import { filterFunctions } from "../functionFilters.js";

const FNS = [
  { id: "pkg/a.py/f1", name: "load_config", class_name: null, file: "pkg/a.py", is_ground_truth: true },
  { id: "pkg/a.py/f2", name: "save_config", class_name: null, file: "pkg/a.py", is_ground_truth: false },
  { id: "pkg/b.py/Lexer/run", name: "run", class_name: "Lexer", file: "pkg/b.py", is_ground_truth: true },
  { id: "pkg/c.py/Parser/walk", name: "walk", class_name: "Parser", file: "pkg/c.py", is_ground_truth: false },
];

test("filterFunctions with an empty filter returns all rows", () => {
  assert.equal(filterFunctions(FNS, "").length, FNS.length);
  assert.equal(filterFunctions(FNS, "   ").length, FNS.length);
});

test("filterFunctions matches by function name (case-insensitive substring)", () => {
  const out = filterFunctions(FNS, "config");
  assert.deepEqual(
    out.map((f) => f.id),
    ["pkg/a.py/f1", "pkg/a.py/f2"]
  );
  // Case insensitive
  assert.equal(filterFunctions(FNS, "CONFIG").length, 2);
});

test("filterFunctions matches by class name", () => {
  const out = filterFunctions(FNS, "Lexer");
  assert.deepEqual(
    out.map((f) => f.id),
    ["pkg/b.py/Lexer/run"]
  );
  // The "Parser" class must not be matched by an unrelated query.
  assert.equal(filterFunctions(FNS, "lex").length, 1);
});

test("filterFunctions matches by file path", () => {
  const out = filterFunctions(FNS, "pkg/b.py");
  assert.deepEqual(
    out.map((f) => f.id),
    ["pkg/b.py/Lexer/run"]
  );
});

test("filterFunctions returns an empty array when nothing matches", () => {
  assert.deepEqual(filterFunctions(FNS, "no-such-thing"), []);
});

test("filterFunctions with onlyEdits=true keeps only is_ground_truth items", () => {
  const out = filterFunctions(FNS, "", { onlyEdits: true });
  assert.deepEqual(
    out.map((f) => f.id),
    ["pkg/a.py/f1", "pkg/b.py/Lexer/run"]
  );
});

test("filterFunctions combines text filter and onlyEdits", () => {
  const out = filterFunctions(FNS, "config", { onlyEdits: true });
  assert.deepEqual(
    out.map((f) => f.id),
    ["pkg/a.py/f1"]
  );
});

test("filterFunctions tolerates missing class_name (treats as empty string)", () => {
  const fns = [{ id: "x", name: "abc", class_name: null, file: "y.py", is_ground_truth: false }];
  // Should match "abc" without crashing
  assert.equal(filterFunctions(fns, "abc").length, 1);
  // Should also match the empty class_name query "y.py" via the file field
  assert.equal(filterFunctions(fns, "y.py").length, 1);
});

test("filterFunctions does not crash on non-string fields", () => {
  const fns = [{ id: "x", name: 42, class_name: undefined, file: "y.py", is_ground_truth: false }];
  // Empty filter still returns the row.
  assert.equal(filterFunctions(fns, "").length, 1);
  // Non-string name/class fields are treated as empty strings, so "42" does
  // not match by name — but it does not crash.
  assert.equal(filterFunctions(fns, "42").length, 0);
  // Matching on the file path still works.
  assert.equal(filterFunctions(fns, "y.py").length, 1);
});
