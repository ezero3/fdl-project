import assert from "node:assert/strict";
import test from "node:test";
import { classify, letterbox, oneHotView, softmax } from "./wafer.mjs";

test("rectangular map with centred padding and one-hot background", () => {
  const map = letterbox([[1, 2]], 64);
  assert.deepEqual([...map.slice(1023, 1026)], [0, 1, 1]);
  assert.deepEqual([...map.slice(1055, 1057)], [1, 2]);
  assert.deepEqual([...map.slice(3071, 3073)], [2, 0]);
  const data = oneHotView(map, 0);
  assert.equal(data[0], 1);
  for (let i = 0; i < map.length; i++) {
    assert.equal(data[i + map[i] * map.length], 1);
    assert.equal(data[i] + data[i + map.length] + data[i + 2 * map.length], 1);
  }
});

test("nearest-exact downsampling and ties-to-even letterbox height", () => {
  const row = Array.from({ length: 128 }, (_, i) => i % 2);
  const out = letterbox(Array(5).fill(row), 64);
  assert.equal(out.reduce((a, b) => a + b), 128);
  assert.equal(out.indexOf(1), 31 * 64);
});

test("eight symmetries match rotation then horizontal mirror", () => {
  const expected = ["1200", "2010", "0021", "0102", "2100", "0201", "0012", "1020"];
  for (const [view, states] of expected.entries()) {
    const data = oneHotView([1, 2, 0, 0], view);
    assert.equal(Array.from({ length: 4 }, (_, i) => data[4 + i] + 2 * data[8 + i]).join(""), states);
  }
});

test("average probabilities before applying multipliers", () => {
  const first = [1000, 0, ...Array(7).fill(-1000)];
  const other = [0, 1, ...Array(7).fill(-1000)];
  const views = [first, ...Array(7).fill(other)];
  const result = classify(views, [2, ...Array(8).fill(1)]);
  assert.deepEqual([result.plain, result.tta, result.weighted], [0, 1, 0]);
  assert.ok(Math.abs(result.mean[0] - (1 + 7 / (1 + Math.E)) / 8) < 1e-12);
  assert.equal(classify(Array(8).fill(Array(9).fill(0)), Array(9).fill(1)).weighted, 0);
});

test("reject malformed inputs", () => {
  for (const map of [[], [[]], [[1], [1, 2]], [[3]], [[-1]], [[null]], [[1.5]]])
    assert.throws(() => letterbox(map, 64));
  assert.throws(() => letterbox([[1]], 63));
  assert.throws(() => oneHotView([0], 8));
  assert.throws(() => softmax(Array(9).fill(NaN)));
  assert.throws(() => classify([], []));
  assert.throws(() => classify(Array(8).fill(Array(9).fill(0)), Array(9).fill(0)));
});
