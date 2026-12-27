# Replaying the historical WM-811K test results

Seven of eight macro-F1 values reproduce [slide 16](../presentation/oral_presentation_slides.pdf)
at four decimal places. All four adjusted values match. This replay used
the same 17,296 test maps as the original benchmark. It provides no new
independent sample for model selection.

| Model | Slide plain | Replay plain | Slide adjusted | Replay adjusted | Plain accuracy | Adjusted accuracy |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-34 | 0.9016 | 0.9015926 | 0.9156 | 0.9155595 | 97.98% | 98.28% |
| ViT-B/32 | 0.9004 | 0.9004471 | 0.9103 | 0.9102916 | 98.05% | 98.24% |
| ConvNeXt 128 | 0.8977 | 0.8976897 | 0.9042 | 0.9042472 | 97.90% | 98.05% |
| Dilated CNN | 0.8858 | **0.8857061** | 0.8934 | 0.8933875 | 97.44% | 97.91% |

The plain dilated CNN result rounds to 0.8857. Its difference from the slide
(−0.0000939) exceeds half a unit in the fourth decimal place. Recomputing
macro-F1 directly from the nine class counts in the confusion matrix confirms
the replay value. The original prediction rows were unavailable to diagnose
the difference. The presentation remains unchanged.

Run `uv run --locked python scripts/verify_holdout.py` to recalculate the
table from the [class counts](holdout-counts.csv). The [reproducibility
guide](reproducibility.md) explains which checks require external artifacts.

## What the class scores show

The minimum and maximum adjusted F1 across the four checkpoints agree with
all nine ranges on slide 16 at three decimal places. For example, Scratch
ranges from 0.771 to 0.837. For the dilated CNN, false positives for Scratch
fell from 78 to 26, while correctly detected scratches fell from 109 to 91
out of 119. A gain in macro-F1 can coexist with lower recall for a defect.

| Model | Adjusted macro-F1, 95% interval | Scratch precision | Scratch recall |
|---|---:|---:|---:|
| ResNet-34 | 0.8964–0.9302 | 94/112 | 94/119 |
| ViT-B/32 | 0.8895–0.9257 | 108/139 | 108/119 |
| ConvNeXt 128 | 0.8842–0.9190 | 107/140 | 107/119 |
| Dilated CNN | 0.8679–0.9104 | 91/117 | 91/119 |

The percentile intervals use 1,000 row resamples with seed 86 and fixed
decisions. They omit within-lot dependence and uncertainty in weight fitting.
Only 15 test maps belong to Near-full. Treat small score differences as
descriptive, without inferring which architecture generalizes best.

## Protocol

1. Freeze the four [validation checkpoints](validation-evidence.md), their
   class multipliers, file digests, split indices and class order. Check
   lot separation and confirm the validation scores before test inference.
2. Run each checkpoint once over the [persisted test split](../data/splits/README.md)
   with its original preprocessing and eight square symmetries. Reuse the
   identity pass for plain prediction. Average probabilities across all eight
   views, multiply by the frozen validation weights and take the argmax for
   adjusted prediction. No fitting or checkpoint selection uses test labels.
3. [Score the paired predictions](../src/fdl_project/evaluation/holdout.py)
   after verifying source indices and labels. Check the weight file against
   the digest fixed for that checkpoint. Recompute each metric from the
   saved decisions and compare with the slide at its displayed precision.

Inference used an isolated Python 3.11.18 environment with PyTorch 2.14.1+cu130
on an RTX 5060 Laptop GPU, FP32 with TF32 disabled. This GPU environment sits
outside the project's declared Python versions. The locked CPU environments
on Python 3.12 and 3.13 agreed on all scores, matrices and intervals within
1e-12 using the same cached predictions. Raw maps, checkpoints, per-row
predictions and weight files are external to this repository.

The regression checks below use synthetic arrays and never read test maps.

```bash
uv run --locked pytest -q tests/test_frozen_pair.py
```
