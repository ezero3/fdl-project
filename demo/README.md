# Local wafer map preview

The browser compares two models on 27 selected validation maps. Each of the nine classes includes a correct classification and an error for each model in single-view mode. These selected cases cannot estimate performance on a population.

## Run locally

Use an existing project environment with Python 3.12 or 3.13, Node.js 24 and Microsoft Edge. Run these commands from the repository root. Replace the two paths with local directories outside the checkout. Use a new, empty directory for the preview.

```sh
npm ci --prefix demo --ignore-scripts
uv run --locked python demo/build.py --inputs /path/to/verified-sample --packages demo/node_modules --output /path/to/preview
uv run --locked python demo/serve.py /path/to/preview
```

Open `http://127.0.0.1:8741/`. Stop the server with Ctrl+C. To revert a preview, restart the server with the previous output directory. The server binds to loopback and serves only files in the generated directory. Never point it at a dataset, project checkout or working directory with private files.

The private input bundle must come from the trusted validation run. It contains `SHA256.txt`, `maps.json` with 60 ordered maps, and matching `dil` and `conv` files. Each model needs a single-file ONNX graph and an NPZ with ordered sample IDs, labels, single-view and eight-view probabilities and frozen class multipliers. The builder checks digests and label alignment before selecting examples. Keep all inputs and outputs private. The generated directory includes the two models and validation maps.

## Check the preview

Run `npm test --prefix demo` for the numerical and display tests. With the local server running, use `npm run test:browser --prefix demo` for the full interactive check. Set `EDGE_PATH` to override the Edge executable. The tests cover all 108 decisions, keyboard navigation, touch emulation, saved predictions, recovery, model loading and automated accessibility checks.

The worker starts with the 64 px dilated CNN and loads 128 px ConvNeXt on demand. Live results must match the saved decision and each reference probability within 0.00005. If loading or verification fails, the page labels the saved results and offers a retry. In eight-view mode the bars display unweighted means, sorted by the weighted decision score.
