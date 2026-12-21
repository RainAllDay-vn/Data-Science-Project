// Tests for the tiny singular/plural helper.

import { test } from "node:test";
import assert from "node:assert/strict";

import { pluralize } from "../pluralize.js";

test("pluralize uses the singular form when n === 1", () => {
  assert.equal(pluralize(1, "entry"), "entry");
  assert.equal(pluralize(1, "file"), "file");
  assert.equal(pluralize(1, "match"), "match");
});

test("pluralize appends 's' to the singular form for n !== 1", () => {
  assert.equal(pluralize(0, "file"), "files");
  assert.equal(pluralize(2, "file"), "files");
  assert.equal(pluralize(100, "file"), "files");
});

test("pluralize uses an explicit plural form when provided", () => {
  assert.equal(pluralize(1, "match", "matches"), "match");
  assert.equal(pluralize(2, "match", "matches"), "matches");
  // Words that don't follow the simple "+s" rule can be overridden.
  assert.equal(pluralize(1, "category", "categories"), "category");
  assert.equal(pluralize(2, "category", "categories"), "categories");
});
