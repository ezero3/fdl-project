# Wafer Map Failure Pattern Classification

We trained deep learning models to recognize patterns of failed chips on semiconductor wafers, from clusters near the center to rings along the edge. Grouping similar maps can help quality engineers decide which wafers to investigate together.

**172,950 labeled maps · 9 classes · 0.9156 test macro-F1 with ResNet-34**

**[Try WaferScope](https://simone-ragusini.trail-seahorse.workers.dev/en/projects/wafer-classification)** · [View the project slides](presentation/oral_presentation_slides.pdf)

![WaferScope comparing the same Center map. The dilated CNN predicts None at 82.8% and ConvNeXt predicts Center at 97.4%.](docs/assets/waferscope-compare.png)

## Try a case where the models disagree

Choose **Center**, advance to **example 2** and select **Compare**. Each square represents a tested chip, or *die*. The orange squares with dark dots failed the electrical test. Look for a small cluster just above the center.

The dilated convolutional neural network (CNN) predicts `none`, meaning no recognized pattern. ConvNeXt identifies the cluster as `Center`, matching the dataset label. Both models run in the browser. The demo labels saved predictions when live inference is unavailable.

WaferScope uses **27 selected validation maps** to illustrate successes and errors. The four-model benchmark uses a separate test set and also includes ResNet-34 and a Vision Transformer (ViT-B/32).

## What improved on the test set?

**ResNet-34 achieved 0.9156 macro-F1 and 98.28% accuracy** on 17,296 held-out maps. All four models improved when we averaged predictions across eight rotations and reflections, then applied class weights learned on validation. This is test-time augmentation (TTA) with a weighted decision rule.

![Test macro-F1 before and after TTA with class weights. ResNet-34 improved from 0.9016 to 0.9156, ViT-B/32 from 0.9004 to 0.9103, ConvNeXt 128 from 0.8977 to 0.9042 and the dilated CNN from 0.8857 to 0.8934.](docs/assets/test-macro-f1.png)

*Gains use unrounded scores. The [test replay](docs/holdout-replay.md) reproduces all four adjusted scores on slide 16. The single-view dilated CNN score rounds to 0.8857 from the saved counts. The slide reports 0.8858.*

**Fewer false alarms came at a cost.** For the dilated CNN, the adjusted rule cut false alarms for `Scratch` from 78 to 26. It also caught only 91 of 119 actual scratches, down from 109. The choice of rule depends on the cost of missed defects versus unnecessary inspections.

## Why rare patterns matter

Only 172,950 of the 811,457 maps in MIR-WM811K have labels. About 85% of labeled maps belong to `none`. A classifier that always predicts `none` would therefore look good on accuracy while missing every defect pattern. **Macro-F1** gives each class equal weight by averaging its F1 score, a measure that combines precision and recall.

The [nine labels](src/fdl_project/constants.py) cover `Center`, `Donut`, `Edge-Loc`, `Edge-Ring`, `Loc`, `Near-full`, `Random`, `Scratch` and `none`.

## How we tested the models

- **Separate production lots.** We kept every manufacturing lot in one split to prevent related wafers from crossing boundaries. The [split](docs/reports/split_strategy.md) contains 121,063 training, 34,591 validation and 17,296 test maps.
- **Preserve the geometry.** We [resized and padded maps](docs/reports/preprocessing_report.md) while preserving aspect ratio and encoded background, passing dies and failing dies in separate channels.
- **Sample rare patterns more often.** We compared [sampling and loss weighting](docs/reports/class_imbalance_report.md). We gave each training map a sampling weight proportional to the inverse square root of its class frequency.
- **Compare training strategies.** Across [36 recorded runs](docs/experiment-grid.md), we studied rotation, dilation and transfer learning. On validation, free-angle rotation raised the baseline CNN’s `Scratch` F1 from 0.376 to 0.732. We [froze the class weights](docs/validation-evidence.md) before scoring the four finalists on the test set.

## What did the CNN focus on?

These gradient-weighted class activation maps (Grad-CAM) from slide 17 highlight regions that contributed to the dilated CNN’s predictions. Warmer colors indicate a stronger contribution.

| Center · correct | Edge-Ring · correct | Loc · predicted Center |
| :---: | :---: | :---: |
| ![Strong activation around the central cluster](docs/assets/gradcam-center.png) | ![Activation follows the outer ring](docs/assets/gradcam-edge-ring.png) | ![An off-center region on the left contributes to a wrong Center prediction](docs/assets/gradcam-loc.png) |

**Limits.** Heatmaps help inspect decisions but cannot establish a physical cause. Only 15 test maps belong to `Near-full`. Small differences between models deserve caution, and the historical test replay provides no independent evidence from another factory.

## Reproduce the results

Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). In the repository root, run these checks on CPU without the raw dataset, model weights or a tracking account.

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest -q
uv run --locked python scripts/examples/evaluate_dummy_model.py --output-root output/smoke
```

The smoke test uses synthetic predictions and needs a fresh output directory. To check the reported results, run the following commands separately.

- `uv run --locked python scripts/verify_holdout.py --per-class` recalculates the eight test scores from [aggregate counts](docs/holdout-counts.csv).
- `uv run --locked python scripts/verify_validation.py` checks 34,591 saved validation predictions and the three-seed summaries from the imbalance experiment.

<details>
<summary>Train a model, evaluate a checkpoint and generate Grad-CAM maps</summary>

Place a trusted copy of `WM811K.pkl` at `data/MIR-WM811K/WM811K.pkl`. Preserve the original row order and [frozen splits](data/splits/README.md). Only load trusted pickles and checkpoints, as loading can execute code.

```bash
uv run --locked python scripts/train.py configs/train/dilated_style_64.yaml
```

Replace the example paths with your own. Inspection reads checkpoint metadata without loading the dataset. Use validation for model selection and threshold tuning.

```bash
uv run --locked python scripts/posthoc.py --inspect \
    --checkpoint trained-models/checkpoints/best.pt \
    --checkpoints-dir trained-models/checkpoints

uv run --locked python scripts/posthoc.py \
    --checkpoint trained-models/checkpoints/best.pt \
    --split validation --tta --tune-thresholds

uv run --locked python scripts/gradcam.py \
    --checkpoint trained-models/checkpoints/best.pt \
    --classes Center Scratch Edge-Ring Donut \
    --output output/gradcam
```

</details>

## Documentation

- [Reproducibility guide](docs/reproducibility.md) · [Evaluation pipeline](docs/reports/evaluation_pipeline.md) · [Browser demo](demo/README.md)
- [Data exploration](docs/reports/eda_report.md) · [Preparation notebooks](notebooks/preparation/) · [Experiment notebooks](notebooks/experiments/)
- [Experiment walkthrough](docs/experiment-workflow.md) · [Design decisions](docs/design-notes.md) · [Training plan](docs/training-plan.md) · [Hardware benchmarks](docs/phase0-results.md) · [Post-hoc analysis](notebooks/posthoc/posthoc.ipynb)

## Credits and data license

This group project was developed for **Foundations of Deep Learning** at the University of Milano-Bicocca in 2025–2026. The presentation records the original study. WaferScope and the reproducibility checks were added later.

MIR-WM811K is copyright 2015 Jyh-Shing Roger Jang. Retain the [dataset notice and conditions](data/MIR-WM811K/license.txt) and both citations when using or redistributing the data.

1. Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, “Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets,” *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 1–12, 2015. [DOI 10.1109/TSM.2014.2364237](https://doi.org/10.1109/TSM.2014.2364237).
2. [MIR-WM811K: Dataset for wafer map failure pattern recognition](http://mirlab.org/dataset/public/), 2015.
