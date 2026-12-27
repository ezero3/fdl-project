# Wafer Map Failure Pattern Classification

This repository contains the group project developed for the **Foundations of Deep Learning** university course at the University of Milano-Bicocca, academic year 2025/2026.

>**Project Presentation Slides**: The complete slide deck used for the oral presentation defense is available at [`presentation/oral_presentation_slides.pdf`](presentation/oral_presentation_slides.pdf).

## From a silicon wafer to a wafer map

During semiconductor fabrication, hundreds of integrated circuit units (**dies**) are manufactured simultaneously on a circular silicon slice called a **wafer**. After production, electrical testing classifies each die as either functional or failing.

A **wafer map** is the resulting 2D spatial grid representing these test outcomes across the wafer surface. Rather than an ordinary natural image, it is a topological map whose failure geometry (such as rings along the edge, center clusters, or scratches) reflects specific equipment faults and fabrication issues. Automatically classifying these spatial patterns supports faster root-cause analysis and quality control.

![Stylized examples of Center, Edge-Ring, and Scratch wafer-map patterns](docs/assets/wafer-map-patterns.svg)

*Schematic wafer map representations: passing dies (green), failing dies (red), and exterior background.*

## The problem

Given a wafer map, the project aims to train and evaluate a deep learning model that assigns it to one of the known failure-pattern categories in **MIR WM-811K**:

- `Center`
- `Donut`
- `Edge-Loc`
- `Edge-Ring`
- `Loc`
- `Near-full`
- `Random`
- `Scratch`
- `none` (no recognized failure pattern)

These are the literal label strings used by the dataset and by the canonical class encoding in [`src/fdl_project/constants.py`](src/fdl_project/constants.py); alternative spellings and orderings are rejected rather than normalized.

This is a multiclass image-classification problem, but it presents several challenges beyond a conventional benchmark:

- wafer maps have varying spatial dimensions and die layouts;
- only part of the complete collection has expert-assigned labels;
- the labeled classes are highly imbalanced;
- the `none` class dominates, while some failure patterns are rare;
- resizing or padding must preserve meaningful spatial structures;
- accuracy alone can hide weak performance on minority failure classes.

The work will therefore include dataset exploration, a reproducible preprocessing pipeline, model development, controlled experiments, and both quantitative and qualitative error analysis. Evaluation should emphasize the confusion matrix, per-class precision, recall and F1-score, and macro-averaged F1 in addition to overall accuracy.

## Dataset

The project uses the **MIR WM-811K** dataset, a real-world collection of **811,457 wafer maps** from semiconductor fabrication. Approximately **172,950 maps have an assigned label**, while the remaining maps are unlabeled. The labeled portion contains the eight recognized defect patterns plus the `none` category and is strongly imbalanced.

- **Official download:** [MIR-WM811K.zip](http://mirlab.org/dataSet/public/MIR-WM811K.zip)
- **Input:** two-dimensional wafer maps
- **Task:** failure-pattern classification
- **Full collection:** 811,457 maps
- **Labeled subset:** approximately 172,950 maps

The dataset archive is intentionally not committed to Git. Downloaded data, generated artifacts, and trained weights should be stored locally in their designated directories and managed according to the repository's version-control policy.

---

## Workflow & Experimental Methodology

The goal of this project was to understand how modern deep learning approaches handle spatial structures under extreme class imbalance and domain constraints. Rather than jumping directly into complex black-box architectures, we designed a structured, hypothesis-driven workflow:

### 1. Handling Class Imbalance & Lot Leakage
- **Lot-Stratified Data Split**: In semiconductor manufacturing, wafers are processed in batches called **lots** (`lotName`). Wafers within the same lot share similar tool conditions and failure modes. Splitting wafers purely at random would cause massive data leakage between train and test. In [`notebooks/preparation/split_data.ipynb`](notebooks/preparation/split_data.ipynb) (documented in [`docs/reports/split_strategy.md`](docs/reports/split_strategy.md)), we developed a lot-aware partitioning algorithm keeping every lot strictly within one split, achieving an exact 70% Train, 20% Validation, and 10% Test allocation where all 9 classes maintain their relative proportions.
- **Imbalance Mitigation**: With `none` representing over 85% of wafers and `Near-full` accounting for only 104 training examples (a 992:1 ratio), we evaluated multiple imbalance techniques in [`notebooks/preparation/class_imbalance_analysis.ipynb`](notebooks/preparation/class_imbalance_analysis.ipynb). The best-performing approach was **inverse-square-root weighted sampling** ($w_c \propto 1 / \sqrt{N_c}$), which moderates majority dominance without discarding data, while validation and test sets remained unweighted to preserve their natural real-world distribution.

### 2. Preprocessing & The Role of the Baseline CNN
- **Categorical Image Preprocessing**: Wafer maps have diverse spatial dimensions (from $10 \times 10$ to $212 \times 212$) and discrete die status values (`0`: background, `1`: normal die, `2`: defective die). We compared continuous interpolation vs discrete transformations in [`notebooks/preparation/preprocessing_comparison.ipynb`](notebooks/preparation/preprocessing_comparison.ipynb), establishing a deterministic pipeline using **aspect-ratio preserving letterbox resizing** and **one-hot categorical encoding** (producing a 3-channel binary tensor of shape `(3, H, W)`).
- **Baseline CNN as a Controlled Testbed**: We implemented a lightweight **`BaselineCNN`** (~157k parameters) in [`src/fdl_project/models/baseline_cnn.py`](src/fdl_project/models/baseline_cnn.py). Because it was fast and reproducible, it served as the baseline to isolate and validate core pipeline choices:
  - Validating the superiority of one-hot binary encoding over grayscale conversion.
  - Comparing loss formulations (Cross-Entropy vs Focal Loss).
  - Screening augmentation policies before scaling to larger models.

### 3. Data Augmentation & Spatial Inductive Biases
- **Rotational Invariance**: Silicon wafers are circular, meaning defects have no privileged orientation. Introducing **continuous free-angle rotation** ($\theta \in [0, 360^\circ]$) in [`src/fdl_project/data/augmentation.py`](src/fdl_project/data/augmentation.py) proved to be the single most impactful factor in the entire project, boosting Macro-F1 on the baseline CNN from **0.817 to 0.880** and nearly doubling [`Scratch` F1](output/phase2/results_recovered_from_wandb.csv) from 0.376 to 0.732.
- **Dilated Convolutions**: Thin scratches and boundary rings span across the entire wafer surface. We introduced a **`DilatedCNN`** using stacked atrous convolutions ($r \in \{1, 2, 4, 8\}$) without spatial downsampling. Dilation markedly improved receptive field coverage for the CNN (+0.0636 Macro-F1), though on architectures that already downsample (like ConvNeXt), dilation yielded diminishing returns.

### 4. Model Architectures & Experimental Grid
We explored a wide spectrum of neural architectures to evaluate how different inductive biases behave on wafer maps:
- **Models Built From Scratch (Custom Implementations)**:
  - **`WaferResNet`**: Residual networks with identity shortcut connections to prevent vanishing gradients.
  - **`ConvNeXt-Style`**: Modernized pure convolutional architecture using $7 \times 7$ depthwise convolutions and inverted bottlenecks.
  - **`DilatedCNN`**: Multi-scale receptive field network maintaining full $64 \times 64$ spatial resolution without pooling.
  - **`DenseNet-Style` & `Inception-Style`**: Feature reuse and multi-scale kernel blocks.
  - **`ViT-Style`**: A pure Vision Transformer built from scratch to test self-attention directly on wafer patches.
- **Pre-trained Backbones & Transfer Learning**:
  - We adapted standard models pre-trained on [ImageNet-1k](https://www.image-net.org/) from [Torchvision](https://pytorch.org/vision/stable/models.html) (**ResNet-18**, **ResNet-34**, **ConvNeXt-Tiny**, **EfficientNet-B0**, and **ViT-B/32**).
  - We systematically tested **two transfer learning regimes**:
    1. *Frozen Backbone*: Keeping the feature extractor fixed and training only the MLP classifier head (which performed poorly, ~0.73 Macro-F1).
    2. *End-to-End Fine-Tuning*: Training with discriminative learning rates (encoder at $10^{-5}$, head at $10^{-3}$), which unlocked the full potential of pre-trained weights (~0.904 Macro-F1).
- **Ablation Parameters**: Across 36+ tracked runs, we systematically varied input resolution ($64 \times 64$ vs $128 \times 128$ vs $224 \times 224$), model parameter capacity, loss functions, learning rates, and augmentation strategies (documented in [`docs/experiment-grid.md`](docs/experiment-grid.md)).

### 5. Experiment Tracking & Google Colab Acceleration
- **Experiment Tracking with Weights & Biases**: All training runs, learning curves, GPU metrics, and per-class validation F1-scores were logged live using **[Weights & Biases (W&B)](https://wandb.ai/vlad-yelisieiev-bicocca-milano-bicocca/wm811k-wafer-defects)**. The dashboard allowed us to objectively compare convergence rates and spot overfitting early.
- **Google Colab Cloud Execution**: While development, modular packaging, and test suites were maintained locally, resource-intensive training sweeps and transformer fine-tuning were run on [Google Colab](https://colab.research.google.com/) using interactive driver notebooks in [`notebooks/experiments/`](notebooks/experiments/) to take advantage of cloud GPUs.

### 6. Results, Post-Hoc Calibration & Explainability (Grad-CAM)
- **Plain validation macro-F1** across the [recorded experiments](docs/experiment-grid.md)
  - Fine-tuned ResNet-34 and ViT-B/32 scored **0.9041** and **0.9029**.
  - The 128px ConvNeXt (2,675,849 parameters) scored **0.8988**. The smaller 64px ConvNeXt (414k parameters) scored **0.8883**.
  - The 298k-parameter dilated CNN trained with rotation scored **0.8852** in the [slide 16 comparison](docs/validation-evidence.md). A separate run with `dihedral8` scored **0.8995**.
- **Historical test results** on 17,296 maps
  - We averaged softmax probabilities across eight rotations and reflections (TTA), then applied [class multipliers](src/fdl_project/evaluation/postprocessing.py) fitted on validation.
  - Adjusted macro-F1 was **0.9156** for ResNet-34, **0.9103** for ViT-B/32, **0.9042** for ConvNeXt and **0.8934** for the dilated CNN. The [test replay](docs/holdout-replay.md) documents the plain scores, uncertainty and one discrepancy with the slide.
- **Explainable AI with Grad-CAM**: In [`scripts/gradcam.py`](scripts/gradcam.py) and [`notebooks/posthoc/posthoc.ipynb`](notebooks/posthoc/posthoc.ipynb), we implemented Grad-CAM across best-performing models to verify that predictions rely on genuine failure shapes:
  - Confirmed that models focus on circular outer rings for `Edge-Ring`, concentrated interior cores for `Center`/`Donut`, and continuous diagonal trajectories for `Scratch`, ruling out spurious background die correlations.

---

## Quickstart & Reproduction

### 1. Environment Setup

Use Python 3.12 or 3.13 and [`uv`](https://docs.astral.sh/uv/). Run these commands from the repository root after cloning.

```bash
git clone https://github.com/ezero3/fdl-project.git
cd fdl-project
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest -q
uv run --locked python scripts/examples/evaluate_dummy_model.py --output-root output/smoke
```

The [evaluation example](scripts/examples/evaluate_dummy_model.py) uses synthetic predictions on CPU. Use a fresh output directory for each run. These checks require no dataset, trained weights or tracking account.

#### Verify saved results on CPU

Run `uv run --locked python scripts/verify_validation.py` to recalculate scores and the confusion matrix for 34,591 saved validation predictions using seed 88. The command also checks the three-seed means from the imbalance experiment's run summaries. It runs locally without the raw dataset or any model weights. See [validation evidence and limitations](docs/validation-evidence.md) for the distinction between these checks and model inference.

Run `uv run --locked python scripts/verify_holdout.py` to recalculate the eight test scores from [aggregate counts](docs/holdout-counts.csv). Add `--per-class` for precision, recall, F1 and support. This check uses no model, raw wafer map or individual test prediction. The [reproducibility guide](docs/reproducibility.md) explains the inputs and expected results for each check.

#### Optional steps with external data

For the following steps, place a trusted copy of `WM811K.pkl` at `data/MIR-WM811K/WM811K.pkl`. Keep the [frozen split indices](data/splits/README.md) with their original row order. Use the synced kernel for the [preparation notebooks](notebooks/preparation/). Running `split_data.ipynb` regenerates the split files and is unnecessary for training.

### 2. Running Training

Pass the experiment YAML as a positional argument. Use a separate `--override KEY=VALUE` for each override.

```bash
uv run --locked python scripts/train.py configs/train/dilated_style_64.yaml
```

### 3. Evaluating Checkpoints & Post-Hoc Scoring

Replace the example path with a trusted project checkpoint. Pickle and checkpoint loading can execute code, including during inspection. Use `--checkpoint` once per individual file and `--checkpoints-dir` for a directory containing run subfolders. The options can be combined. Inspection reads checkpoint metadata without the dataset.

```bash
uv run --locked python scripts/posthoc.py --inspect \
    --checkpoint trained-models/checkpoints/best.pt \
    --checkpoints-dir trained-models/checkpoints
```

Use validation for model selection, including TTA and class-weight tuning. Reserve the frozen test set for final evaluation.

```bash
uv run --locked python scripts/posthoc.py \
    --checkpoint trained-models/checkpoints/best.pt \
    --split validation --tta --tune-thresholds
```

### 4. Generating Grad-CAM Visualizations

Generate spatial saliency heatmaps for defect classes:

```bash
uv run --locked python scripts/gradcam.py \
    --checkpoint trained-models/checkpoints/best.pt \
    --classes Center Scratch Edge-Ring Donut \
    --output output/gradcam
```

---

## Technical Documentation & In-Depth Reports

For readers and reviewers interested in delving deeper into the engineering decisions, hardware benchmarks, and statistical evaluations, detailed technical reports are available under [`docs/`](docs/):

- [`docs/design-notes.md`](docs/design-notes.md): In-depth engineering rationale covering categorical vs. intensity mappings, downscaling analysis, and architectural choices.
- [`docs/experiment-grid.md`](docs/experiment-grid.md): Comprehensive benchmark table covering all **36 recorded runs** with 95% bootstrap confidence intervals and per-class metrics.
- [`docs/training-plan.md`](docs/training-plan.md): The phased experimental methodology (from baseline screening to architecture selection).
- [`docs/phase0-results.md`](docs/phase0-results.md): Hardware profiling and GPU memory benchmarks on NVIDIA T4 (Google Colab).
- [`docs/ROADMAP.md`](docs/ROADMAP.md): Project development backlog, team coordination, and priority milestones.
- [`presentation/oral_presentation_slides.pdf`](presentation/oral_presentation_slides.pdf): Complete slide deck for the oral presentation.
- Specialized topic reports:
  - [`docs/reports/eda_report.md`](docs/reports/eda_report.md): Exploratory data analysis and defect topological characteristics.
  - [`docs/reports/split_strategy.md`](docs/reports/split_strategy.md): Detailed lot-stratified group split formulation.
  - [`docs/reports/preprocessing_report.md`](docs/reports/preprocessing_report.md): Aspect ratio preservation and discrete state encoding benchmark.
  - [`docs/reports/class_imbalance_report.md`](docs/reports/class_imbalance_report.md): Full comparison of imbalance mitigation strategies.

## Dataset license and references

MIR-WM811K is copyright 2015 Jyh-Shing Roger Jang. Retain the [dataset copyright notice and redistribution conditions](data/MIR-WM811K/license.txt) and both citations when using or redistributing the data.

1. Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, “Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets,” *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, pp. 1–12, Feb. 2015. [DOI 10.1109/TSM.2014.2364237](https://doi.org/10.1109/TSM.2014.2364237).
2. [MIR-WM811K: Dataset for wafer map failure pattern recognition](http://mirlab.org/dataset/public/), 2015.
