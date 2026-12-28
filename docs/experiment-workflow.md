# From raw wafer maps to the four finalists

The [experiment grid](experiment-grid.md) records 36 runs on validation data. The [test replay](holdout-replay.md) evaluates four specific checkpoints on a separate set of production lots.

## Prepare the data

1. Inspect map dimensions, die states and labels in the [exploration notebook](../notebooks/preparation/eda_wm811k_validation.ipynb). The [split notebook](../notebooks/preparation/split_data.ipynb) groups wafers by production lot. Use the existing [split indices](../data/splits/README.md) to reproduce the experiments. Rerunning the notebook writes split files.
2. Compare resizing and encoding in the [preprocessing notebook](../notebooks/preparation/preprocessing_comparison.ipynb). Nearest-neighbor resizing preserves discrete die states. Letterboxing keeps the aspect ratio. One-hot encoding gives each state a separate channel.
3. Review the [class imbalance experiment](../notebooks/preparation/class_imbalance_analysis.ipynb). The training split has 103,199 maps labeled `none` and 104 labeled `Near-full`. We compared sampling and loss weighting while retaining the observed class mix in validation and test.

## Compare training strategies

The [baseline CNN](../src/fdl_project/models/baseline_cnn.py) let us compare preprocessing, cross-entropy, focal loss and [augmentation](../src/fdl_project/data/augmentation.py) before scaling up. Free-angle rotation raised baseline validation macro-F1 from 0.8173 to 0.8800 in the [recorded runs](../output/phase2/results_recovered_from_wandb.csv). Repeated runs with the same configuration varied, so small differences merit caution.

The [experiment notebooks](../notebooks/experiments/) cover custom convolutional networks and vision transformers, plus transfer learning with ImageNet backbones. We compared frozen encoders against end-to-end fine-tuning. For ResNet-18, validation macro-F1 rose from 0.7351 with a frozen backbone to 0.8938 with fine-tuning.

Dilation increased the receptive field without reducing spatial resolution. At 64 × 64, the dilated CNN with rotation scored 0.8852 versus 0.8216 for the control. The 128 × 128 ConvNeXt already reduced spatial resolution between stages and saw no comparable benefit. See the [design notes](design-notes.md), [training plan](training-plan.md) and [hardware profile](phase0-results.md).

## Identify the checkpoints

| Model | Input | Single-view validation macro-F1 | Adjusted validation macro-F1 |
| --- | ---: | ---: | ---: |
| Fine-tuned ResNet-34 | 128 × 128 | 0.9041 | 0.9148 |
| Fine-tuned ViT-B/32 | 224 × 224 | 0.9029 | 0.9160 |
| ConvNeXt trained from scratch | 128 × 128 | 0.8988 | 0.9109 |
| Dilated CNN trained with rotation | 64 × 64 | 0.8852 | 0.9005 |

The [validation evidence](validation-evidence.md) explains the 0.9041 versus 0.9042 difference for ResNet-34 on slide 16. The ConvNeXt finalist has 2,675,849 parameters. The 414k-parameter variant scored 0.8883 at 64 × 64. The dilated CNN with `dihedral8` augmentation scored 0.8995 in a separate run.

We averaged class probabilities over eight square symmetries and fitted one multiplier per class on validation. The [decision rule](../src/fdl_project/evaluation/postprocessing.py) chooses the highest weighted score. Since we used the same validation split to fit those multipliers, use the test scores for the final comparison.

## Inspect errors

Compare the [post-hoc analysis](../notebooks/posthoc/posthoc.ipynb) with the [Grad-CAM script](../scripts/gradcam.py) and slides 17–19 of the [presentation](../presentation/oral_presentation_slides.pdf). A highlighted region can accompany an incorrect label. Compare both correct and incorrect decisions before drawing conclusions about the features a model uses.

For the commands and required files, see the [README](../README.md) and [reproducibility guide](reproducibility.md). The [historical roadmap](ROADMAP.md) preserves the original planning context.
