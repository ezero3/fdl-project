import { test } from "node:test";
import assert from "node:assert/strict";
import { describe, percent, rank } from "./src/display.mjs";

test("the adjusted ranking retains the unweighted probabilities", () => {
  const values = [0.6, 0.4, ...Array(7).fill(0)];
  const weights = [0.5, ...Array(8).fill(1)];
  assert.equal(rank(values, weights, false)[0].index, 0);
  assert.deepEqual(rank(values, weights, true)[0], {index: 1, p: 0.4, score: 0.4});
  assert.equal(values[0], 0.6);
});

test("ties use the original class order and invalid model output fails", () => {
  const weights = Array(9).fill(1);
  assert.equal(rank(Array(9).fill(1/9), weights, true)[0].index, 0);
  assert.throws(() => rank([], weights, true));
  assert.throws(() => rank(Array(9).fill(NaN), weights, true));
  assert.throws(() => rank(Array(9).fill(-1), weights, true));
});

test("tiny values and near-certain predictions keep meaningful precision", () => {
  assert.equal(percent(0.000001), "<0.1%");
  assert.equal(percent(0.99999), ">99.9%");
  assert.equal(percent(0.887), "88.7%");
  assert.equal(percent(0), "0.0%");
});

test("the spatial description counts failed and working dies independently", () => {
  const stats = describe([[0,1,2],[0,2,1],[1,1,0]]);
  assert.equal(stats.pass, 4);
  assert.equal(stats.fail, 2);
  assert.match(stats.description, /upper right 1/);
  assert.match(stats.description, /center 1/);
});
