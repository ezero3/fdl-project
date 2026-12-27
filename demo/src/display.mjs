export const names = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "None"];
export const models = { dil: "Dilated CNN", conv: "ConvNeXt" };

export function rank(probs, weights, augmented) {
  if (probs.length !== names.length || probs.some(p => !Number.isFinite(p) || p < 0 || p > 1.00001))
    throw new Error("Invalid probabilities");
  const scores = probs.map((p, index) => ({
    index, p, score: augmented ? p * weights[index] : p
  }));
  return scores.sort((a, b) => b.score - a.score);
}

export function percent(p) {
  if (p > 0 && p < 0.0005) return "<0.1%";
  if (p < 1 && p >= 0.9995) return ">99.9%";
  return (100 * p).toFixed(1) + "%";
}

export function describe(map) {
  const height = map.length;
  const width = map[0].length;
  const counts = [0, 0, 0];
  const regions = Array(9).fill(0);
  map.forEach((row, y) => row.forEach((state, x) => {
    counts[state]++;
    if (state === 2) regions[Math.floor(3 * y / height) * 3 + Math.floor(3 * x / width)]++;
  }));
  const places = ["upper left", "upper middle", "upper right", "middle left", "center",
    "middle right", "lower left", "lower middle", "lower right"];
  const description = "Grid of " + width + " columns and " + height + " rows. " +
    counts[1] + " dies passed and " + counts[2] + " failed. Failed dies by region, in a three by three grid: " +
    regions.map((n, i) => places[i] + " " + n).join(", ") + ".";
  return { width, height, pass: counts[1], fail: counts[2], description };
}

export function draw(canvas, map, small = false) {
  const ctx = canvas.getContext("2d");
  const size = canvas.width;
  const height = map.length;
  const width = map[0].length;
  const cell = size * (small ? 0.98 : 0.89) / Math.max(width, height);
  ctx.clearRect(0, 0, size, size);
  if (!small) {
    ctx.strokeStyle = "#658098";
    ctx.lineWidth = size / 1050;
    ctx.beginPath();
    for (let i = 0; i < 120; i++) {
      const a = i * Math.PI / 60;
      const r = i % 10 ? 0.485 : 0.47;
      ctx.moveTo(size * (0.5 + r * Math.cos(a)), size * (0.5 + r * Math.sin(a)));
      ctx.lineTo(size * (0.5 + 0.496 * Math.cos(a)), size * (0.5 + 0.496 * Math.sin(a)));
    }
    ctx.stroke();
  }
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const state = map[y][x];
      if (!state) continue;
      const cx = size / 2 + (x + 0.5 - width / 2) * cell;
      const cy = size / 2 + (y + 0.5 - height / 2) * cell;
      const side = cell * (small ? 0.94 : 0.875);
      ctx.fillStyle = state === 1 ? (small ? "#7794af" : "#b6def2") : (small ? "#df581d" : "#ff8146");
      ctx.fillRect(cx - side / 2, cy - side / 2, side, side);
      if (state === 2 && !small) {
        ctx.fillStyle = "#152136";
        ctx.beginPath();
        ctx.arc(cx, cy, cell * 0.182, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
}
