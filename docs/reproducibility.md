# Reproducing the wafer classification results

Start from the repository root with Python 3.12 or 3.13. To verify the
historical test scores, run this command with the Python standard library alone.

```bash
python scripts/verify_holdout.py
```

The check reads two small CSV files. It works offline without raw wafer maps,
checkpoints, a GPU or a tracking account. It checks the arithmetic behind
the reported scores. Establishing how the models made each prediction
requires the original inputs and checkpoints.

## Choose a check

| Goal | Required inputs | What the check establishes |
|---|---|---|
| Check the evaluation pipeline | Locked dependencies, synthetic data | The metric and artifact code works on a known example |
| Check the imbalance experiment | Saved validation predictions and run summaries | Scores, confusion matrix and three-seed means |
| Check the historical test scores | Aggregate counts and class totals | Eight macro-F1 and accuracy values, plus per-class metrics |
| Run a model on validation maps | Trusted WM-811K pickle and an original checkpoint | Compatibility on 36 maps or a full validation run |
| Train a model | Dataset, training configuration and any pretrained backbone weights | A new run, subject to hardware and training variability |

The first three checks run on CPU. For a fresh project environment, install
[uv](https://docs.astral.sh/uv/) and use the committed lockfile. The first
sync needs package downloads unless the packages are already cached.
Use a fresh output directory for the synthetic example.

```bash
uv sync --locked
uv lock --check
uv pip check
uv run --locked ruff check .
uv run --locked pytest -q -W error
uv run --locked python scripts/examples/evaluate_dummy_model.py --output-root output/smoke
uv run --locked python scripts/verify_validation.py
uv run --locked python scripts/verify_holdout.py
uv run --locked python scripts/verify_holdout.py --per-class
```

| CPU check | Expected macro-F1 | Expected accuracy | Evidence |
|---|---:|---:|---|
| Synthetic example | 0.955556 | 0.947368 | Generated labels and predictions |
| Validation, sampler seed 88 | 0.795644 | 0.956202 | 34,591 saved predictions |
| Validation, sampler mean | 0.795463 | 0.957715 | Summaries for seeds 86, 87 and 88 |

The [validation check](validation-evidence.md) matches predictions to their
source indices. It compares scores to archived results within 1e-10 and
float32 probabilities within 1e-6. The imbalance experiment is separate
from the four architecture comparisons below.

## Recalculate the historical test table

Each mode covers the same 17,296 maps. The identity view gives the plain
prediction. The adjusted prediction averages probabilities over eight views
and applies class multipliers fitted on validation. The slide columns come
from [slide 16](../presentation/oral_presentation_slides.pdf). The replay
columns below show the scores obtained from the saved counts.

| Model | Slide plain | Replay plain | Slide adjusted | Replay adjusted | Accuracy plain | Accuracy adjusted |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-34 | 0.9016 | 0.9015926 | 0.9156 | 0.9155595 | 97.98% | 98.28% |
| ViT-B/32 | 0.9004 | 0.9004471 | 0.9103 | 0.9102916 | 98.05% | 98.24% |
| ConvNeXt 128 | 0.8977 | 0.8976897 | 0.9042 | 0.9042472 | 97.90% | 98.05% |
| Dilated CNN | 0.8858 | **0.8857061** | 0.8934 | 0.8933875 | 97.44% | 97.91% |

[The verifier](../scripts/verify_holdout.py) checks the SHA-256 of the
[72 aggregate rows](holdout-counts.csv), normalizing line endings to LF.
It validates class support against the [test totals](../data/splits/class_counts.csv)
and checks that every model and mode accounts for all nine classes.
An inconsistent export fails the command. The Match column compares macro-F1
with the slide at four decimals. The one known difference is displayed as
`no` and does not invalidate the export.

Each row contains true positives (TP), false positives (FP) and false
negatives (FN) derived from one replay confusion matrix. For each class,
precision is TP / (TP + FP), recall is TP / (TP + FN), and F1 is
2TP / (2TP + FP + FN). For example, the adjusted dilated CNN recorded
91 TP, 26 FP and 28 FN for Scratch, giving F1 = 182 / 236 = 0.771186.
Macro-F1 averages the nine unrounded F1 values equally. Accuracy divides
the sum of true positives by 17,296.

These totals do not identify individual predictions or the complete pattern
of errors between classes. The [historical replay](holdout-replay.md)
describes the original inference pass and the 95% bootstrap intervals.
The aggregate check does not repeat inference, fit weights or regenerate
those intervals.

## External artifacts and measured resources

Only load trusted pickles and checkpoints. Check their provenance and follow
the [dataset terms and citations](../data/MIR-WM811K/license.txt). The
[validation instructions](validation-evidence.md) cover the sample check and
resumable validation driver. Both load the full source table into memory.
Use the [persisted lot-level splits](../data/splits/README.md) unchanged.

| Checkpoint | Epoch | Input | Batch | Validation time | Historical test time |
|---|---:|---:|---:|---:|---:|
| ResNet-34 | 36 | 128 px | 128 | 198 s | 96 s |
| ViT-B/32 | 15 | 224 px | 64 | 587 s | 215 s |
| ConvNeXt | 30 | 128 px | 128 | 365 s | 183 s |
| Dilated CNN | 23 | 64 px | 64 | 216 s | 109 s |

These approximate eight-view inference times come from one RTX 5060 Laptop
GPU. The ViT validation run included time on battery power. Peak PyTorch
allocation reached about 1,249 MiB, excluding driver memory. Inference used
FP32 with TF32 disabled and a separate Python 3.11.18 / PyTorch 2.14.1+cu130
environment outside the supported project matrix. Locked CPU environments
on Python 3.12 and 3.13 verified the saved results. The historical replay
used original checkpoints. Full training was not repeated.

## Remaining discrepancies

- ResNet-34 plain validation is 0.9041 at four decimals. The slide reports
  0.9042. The checkpoint and the recalculation agree.
- Dilated CNN plain test is 0.8857 at four decimals. The slide reports
  0.8858. All four adjusted test scores agree with the slide.
- Eight pairs of Scratch scores for other runs in the [experiment grid](experiment-grid.md)
  still lack independent evidence. The two tables should not be used
  interchangeably for those runs.

The original slides are preserved. The historical test used the same
holdout as the course project. Further model selection belongs on validation.
