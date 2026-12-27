// CPU browser checks for the two letterboxed, three-state wafer models.
function roundEven(x) {
  const lower = Math.floor(x);
  return x - lower === 0.5 ? lower + (lower % 2) : Math.round(x);
}

function nearest(i, source, target) {
  // PyTorch nearest-exact uses the pixel centre and single-precision scale.
  return Math.min(source - 1, Math.floor(Math.fround(Math.fround(source / target) * (i + 0.5))));
}

export function letterbox(map, size) {
  if (![64, 128].includes(size)) throw new RangeError("Unsupported wafer size");
  const width = map?.[0]?.length;
  if (!width || !Array.isArray(map) || !map.every(row =>
    Array.isArray(row) && row.length === width && row.every(v => v === 0 || v === 1 || v === 2)
  )) throw new TypeError("Expected a rectangular map of states 0, 1, 2");
  const height = map.length;
  const scale = size / Math.max(width, height);
  const w = Math.max(1, roundEven(width * scale));
  const h = Math.max(1, roundEven(height * scale));
  const top = Math.floor((size - h) / 2);
  const left = Math.floor((size - w) / 2);
  const pixels = new Uint8Array(size * size);
  for (let y = 0; y < h; y++) {
    const row = map[nearest(y, height, h)];
    for (let x = 0; x < w; x++) {
      pixels[(top + y) * size + left + x] = row[nearest(x, width, w)];
    }
  }
  return pixels;
}

export function oneHotView(pixels, view) {
  const n = Math.sqrt(pixels.length);
  if (!Number.isInteger(n) || !Number.isInteger(view) || view < 0 || view > 7)
    throw new RangeError("Expected square input and symmetry 0–7");
  const data = new Float32Array(3 * pixels.length);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      // Read the inverse transform of a counterclockwise rotation then a mirror.
      let col = view < 4 ? x : n - 1 - x;
      let row = y;
      for (let k = 0; k < view % 4; k++) [row, col] = [col, n - 1 - row];
      const state = pixels[row * n + col];
      data[state * pixels.length + y * n + x] = 1;
    }
  }
  return data;
}

export function softmax(logits) {
  if (logits.length !== 9 || !logits.every(Number.isFinite))
    throw new TypeError("Expected nine finite logits");
  const max = Math.max(...logits);
  const exp = Array.from(logits, value => Math.exp(value - max));
  const sum = exp.reduce((a, b) => a + b);
  return exp.map(v => v / sum);
}

function top(values) {
  return values.indexOf(Math.max(...values));
}

export function classify(views, weights) {
  if (views.length !== 8 || weights.length !== 9 || !weights.every(w => Number.isFinite(w) && w > 0))
    throw new TypeError("Expected eight views and nine positive multipliers");
  const probabilities = views.map(softmax);
  const mean = probabilities[0].map((_, i) => probabilities.reduce((s, p) => s + p[i], 0) / 8);
  // Multipliers affect the decision only. The adjusted scores are not probabilities.
  const weighted = top(mean.map((p, i) => p * weights[i]));
  return { probabilities, mean, plain: top(probabilities[0]), tta: top(mean), weighted };
}
