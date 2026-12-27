# WaferScope

The browser compares two models on 27 selected validation maps. Each of the nine classes includes a correct classification and an error for each model in single-view mode. These selected cases cannot estimate performance on a population.

## Run locally

Use an existing project environment with Python 3.12 or 3.13, Node.js 24 and Microsoft Edge. Run these commands from the repository root. Use local directories outside the checkout for the validation bundle, notices and output. Use a new, empty directory for the preview.

Save the unmodified [LICENSE](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/LICENSE) and [ThirdPartyNotices.txt](https://raw.githubusercontent.com/microsoft/onnxruntime/v1.31.1/ThirdPartyNotices.txt) from ONNX Runtime v1.31.1 in the notices directory. The builder checks their SHA-256 digests and copies the original dataset and font notices.

```sh
npm ci --prefix demo --ignore-scripts
uv run --locked python demo/build.py --inputs /path/to/verified-sample --packages demo/node_modules --notices /path/to/notices --output /path/to/preview
uv run --locked python demo/serve.py /path/to/preview
```

Open `http://127.0.0.1:8741/`. Stop the server with Ctrl+C. To revert a preview, restart the server with the previous output directory. The server binds to loopback and serves only files in the generated directory. Never point it at a dataset, project checkout or working directory with private files.

The private input bundle must come from the trusted validation run. It contains `SHA256.txt`, `maps.json` with 60 ordered maps, and matching `dil` and `conv` files. Each model needs a single-file ONNX graph and an NPZ with ordered sample IDs, labels, single-view and eight-view probabilities and frozen class multipliers. The builder checks digests and label alignment before selecting examples. Keep the inputs private. Anyone with access to the site can download both models and the selected examples.

For static hosting, upload only the reviewed output directory. The `_headers` file configures response headers on Cloudflare. Do not add a Worker script, storage bindings or server-side inference. Set `WAFER_URL` to the HTTPS root including its trailing slash to repeat browser tests after release.

## Check the preview

Run `npm test --prefix demo` for the numerical and display tests. With the local server running, use `npm run test:browser --prefix demo` for the full interactive check. Set `EDGE_PATH` to override the Edge executable. The tests cover all 108 decisions, keyboard navigation, touch emulation, saved predictions, recovery, model loading and automated accessibility checks.

The worker starts with the 64 px dilated CNN and loads 128 px ConvNeXt on demand. Live results must match the saved decision and each reference probability within 0.00005. If loading or verification fails, the page labels the saved results and offers a retry. In eight-view mode the bars display unweighted means, sorted by the weighted decision score.
