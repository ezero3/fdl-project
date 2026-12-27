// Load from an isolated localhost origin with the WASM-only runtime files.
// maps must contain validation examples only. Keep the results private.
export async function benchmark(maps, modelUrl, size, weights, measureWarm = true) {
  const start = performance.now();
  const [ort, wafer] = await Promise.all([
    import("./ort.wasm.min.mjs"),
    import("./wafer.mjs"),
  ]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
  const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });

  async function predict(input) {
    const tensor = new ort.Tensor("float32", input, [1, 3, size, size]);
    try {
      const { logits } = await session.run({ wafer: tensor });
      const result = Array.from(logits.data);
      logits.dispose();
      return result;
    } finally {
      tensor.dispose();
    }
  }

  try {
    const first = wafer.softmax(await predict(wafer.oneHotView(wafer.letterbox(maps[0], size), 0)));
    const cold = performance.now() - start;
    const records = [];
    if (measureWarm) {
      for (const map of maps) {
        const t0 = performance.now();
        const pixels = wafer.letterbox(map, size);
        const inputs = [];
        const logits = [];
        let single;
        for (let view = 0; view < 8; view++) {
          const input = wafer.oneHotView(pixels, view);
          inputs.push(input);
          logits.push(await predict(input));
          if (view === 0) {
            wafer.softmax(logits[0]);
            single = performance.now() - t0;
          }
        }
        const result = wafer.classify(logits, weights);
        const multi = performance.now() - t0;
        // Byte comparisons with PyTorch are independent of timing.
        const hashes = await Promise.all(inputs.map(sha256));
        records.push({ single, multi, hashes, logits, ...result });
      }
    }
    return { cold, first, records };
  } finally {
    await session.release();
  }
}

async function sha256(input) {
  const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", input));
  return Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
}
