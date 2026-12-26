# Validation evidence

There are three different sources of evidence. A row of saved predictions supports
a metric calculation. A run summary supports comparison of recorded scores. A
checkpoint supports inference with the original input data. The commands below
use validation only and leave the archived outputs untouched.

## Recalculate the imbalance experiment

Use the repository root with Python 3.12 or 3.13 and the locked environment.

```bash
uv sync --locked
uv run --locked python scripts/verify_validation.py
```

This needs no accounts, raw maps, weights or GPU. The command matches each of the
[34,591 predictions](../output/class_imbalance/selected_validation/predictions.csv)
to its source row in the [validation split](../data/splits/README.md), checks
class order and probabilities, and prints precision, recall, F1, support and a
confusion matrix. Rows are true classes and columns are predicted classes.
It exits with an error on inconsistent records.

For the inverse-square-root sampler at seed 88, expect macro-F1 **0.795644**,
accuracy **0.956202**, balanced accuracy **0.819972** and weighted F1 **0.957875**.
These scores come from class predictions. Loss is outside the check.
The absolute tolerance is 1e-10 for scores and 1e-6 for float32 probability checks.

The second part checks the [run summaries](../output/class_imbalance/run_summary.csv)
against the [strategy means](../output/class_imbalance/strategy_summary.csv).
The screening run with seed 86 and confirmation runs with seeds 87 and 88
contribute equally. Only the representative run above includes row-level predictions.

| Four-epoch strategy | Mean macro-F1 | Mean accuracy |
|---|---:|---:|
| Unweighted cross-entropy | 0.728554 | 0.959026 |
| Inverse-square-root loss weights | 0.771789 | 0.960009 |
| Inverse-square-root sampler | 0.795463 | 0.957715 |

The sampler improved macro-F1 by 0.0669 in this short experiment. The longer
[training comparisons](experiment-grid.md) did not establish the same benefit.

## Read the architecture results

The [experiment grid](experiment-grid.md) lists 36 distinct runs in its main
table. All 36 point estimates fall inside their reported intervals. For the 14
runs with a full class breakdown, the mean of the nine rounded F1 scores agrees
with the recorded macro-F1 to within rounding (absolute difference below 0.00055).
These are consistency checks on summaries. They cannot reconstruct missing
prediction rows, bootstrap intervals or confusion matrices.

- ResNet-34's best-epoch checkpoint records validation macro-F1 0.9040976 at
  epoch 36 (0.9041 rounded). Slide 16 reports 0.9042 for plain validation.
  This difference does not follow from rounding that checkpoint value.
  Both sources are retained pending the original scoring output.
- The [rotation comparison](../output/phase2/results_recovered_from_wandb.csv)
  reports `f1_Scratch` of 0.376 and 0.732 for the baseline and rotation runs.
- The [capacity notebook](../notebooks/experiments/28_capacity_and_resolution.ipynb)
  records 2,675,849 parameters for the 128px ConvNeXt with validation macro-F1
  0.8988. The 414k model at 64px scored 0.8883.
- The dilated CNN in the presentation used rotation (0.8852). The 0.8995 result
  belongs to a different run using `dihedral8`.
- All 14 overlapping `Scratch` values initially differed between the overview and
  the per-class table. Two values were reconciled using saved run outputs.
  ConvNeXt Tiny recorded 0.825 in the original validation CSV and notebook output.
  The [128px custom ViT notebook](../notebooks/experiments/28b_vit_style_128.ipynb)
  prints 0.668 for its own run. The remaining 12 pairs are unresolved.
  Avoid ranking models by these values pending independent verification.

The plain validation scores, adjusted validation scores and held-out scores in
[slide 16](../presentation/oral_presentation_slides.pdf) are distinct. The final
cell of the [post-hoc notebook](../notebooks/posthoc/posthoc.ipynb) selects two
runs and omits the adjustment flags. That cell alone cannot reproduce the four
adjusted results on the slide. Neither command here evaluates the holdout.

## Optional compatibility check with trusted artifacts

Use only a trusted original WM-811K pickle and complete project checkpoints
with verified provenance. Pickle deserialization can execute code. Follow the
[dataset conditions](../data/MIR-WM811K/license.txt). The files are external
to this repository. Supply a concrete file for each `--checkpoint`. Paths may
point to individual files or to a run's `best.pt`.

```bash
uv run --locked python scripts/check_validation_sample.py \
    --dataset data/MIR-WM811K/WM811K.pkl \
    --checkpoint trained-models/checkpoints/best.pt \
    --device cpu
```

The process loads the full source table into memory once. It selects the first
four rows of each class in ascending source-index order among validation rows.
It checks source lots, labels and class mapping, loads the full model state strictly
and applies the checkpoint preprocessing. No external pretrained weights,
augmentation, class-score adjustment or training are needed.

Expect one JSON line per model with 36 rows and nine output classes. A valid
result requires finite logits. The deliberately balanced sample tests model
compatibility only. It cannot provide a comparable benchmark score. CPU is the
default. Use `--device cuda` only in a compatible CUDA environment.
