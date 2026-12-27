import * as ort from "./ort.wasm.min.mjs";
import { letterbox, oneHotView, softmax, classify } from "./wafer.mjs";

ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
const sessions = new Map();

async function load(key, hash) {
  const response = await fetch("./" + key + ".onnx");
  if (!response.ok) throw new Error("Missing model");
  const buffer = await response.arrayBuffer();
  const checksum = await crypto.subtle.digest("SHA-256", buffer);
  const hex = Array.from(new Uint8Array(checksum), b => b.toString(16).padStart(2, "0")).join("");
  if (hash !== hex) throw new Error("Model mismatch");
  return ort.InferenceSession.create(buffer, { executionProviders: ["wasm"] });
}

async function run(key, config, map, augmented, id) {
  const { size, weights, hash } = config;
  if (!sessions.has(key)) sessions.set(key, await load(key, hash));
  const session = sessions.get(key);
  const pixels = letterbox(map, size);
  const views = [];
  for (let view = 0; view < (augmented ? 8 : 1); view++) {
    if (latest !== id) return null;
    const input = new ort.Tensor("float32", oneHotView(pixels, view), [1, 3, size, size]);
    try {
      const { logits } = await session.run({ wafer: input });
      views.push(Array.from(logits.data));
      logits.dispose();
    } finally {
      input.dispose();
    }
  }
  return augmented ? classify(views, weights).mean : softmax(views[0]);
}

// Only execute the most recent pending request. Never overlap WASM sessions.
let latest;
let queue = Promise.resolve();
self.onmessage = ({ data: { id, keys, models, map, augmented } }) => {
  latest = id;
  queue = queue.then(async () => {
    const results = {};
    for (const key of keys) {
      if (latest !== id) return;
      results[key] = await run(key, models[key], map, augmented, id);
    }
    if (latest === id) self.postMessage({ id, results });
  }).catch(() => self.postMessage({ id, error: true }));
};
