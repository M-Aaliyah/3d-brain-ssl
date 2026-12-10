# A Controlled Evaluation of Self-Supervised Pretraining Strategies for 3D Medical Image Segmentation

**Aaliyah Merchant, Ben Glocker and Raghav Mehta**  
Department of Computing, Imperial College London, UK

Research code accompanying our manuscript on self-supervised learning (SSL) for 3D medical image segmentation. This framework supports controlled comparisons of four SSL objectives across backbone architectures, labelled training-data budgets, complementary segmentation metrics and two imaging domains.

The repository documents the experimental pipeline from data preparation and pretraining through independently optimised downstream adaptation, held-out evaluation, statistical analysis and publication figure generation.

---

<p align="center">
  <img src="docs/assets/overview_fig.png" width="100%" alt="Overview of the controlled SSL evaluation framework">
</p>

<p align="center">
  <em>Overview of the experimental framework for evaluating self-supervised pretraining across architectures, imaging modalities and labelled training-data budgets.</em>
</p>

## Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Experimental Pipeline](#experimental-pipeline)
- [Installation and Setup](#installation-and-setup)
- [Datasets](#datasets)
- [Reproducing the Experiments](#reproducing-the-experiments)
  - [1. Data Preparation and Dataset Splits](#1-data-preparation-and-dataset-splits)
  - [2. Self-Supervised Pretraining](#2-self-supervised-pretraining)
  - [3. Hyperparameter Search and Selection](#3-hyperparameter-search-and-selection)
  - [4. Final Downstream Finetuning](#4-final-downstream-finetuning)
  - [5. Label-Efficiency Experiments](#5-label-efficiency-experiments)
  - [6. Frozen-Encoder Ablations](#6-frozen-encoder-ablations)
  - [7. nnU-Net Supervised Reference](#7-nnunet-supervised-reference)
  - [8. Held-Out Evaluation and Result Aggregation](#8-held-out-evaluation-and-result-aggregation)
  - [9. Statistical Analysis](#9-statistical-analysis)
  - [10. Figures](#10-publication-figures)
  - [11. Appendix Tables](#11-appendix-tables)
  - [12. Cardiac Structure and Site-Stratified Analysis](#12-cardiac-structure-and-site-stratified-analysis)
- [Model Checkpoints and Results](#model-checkpoints-and-results)
- [Reproducibility and Availability](#reproducibility-and-availability)
- [Licence](#licence)
- [References](#references)

---

## Overview

The primary downstream task is **brain MRI segmentation** using BraTS2023-MEN.

A second set of experiments evaluates **whole-heart segmentation from cardiac CT**
using CARE-Whole Heart data to explore transfer across imaging modalities and
segmentation targets (tumour segmentation versus anatomical structure segmentation).

The SSL approaches evaluated are:

- **AMAES** - masked reconstruction pretraining [1, 8, 9]
- **FOMO2JOMO** - disentangled cross-contrast reconstruction [3, 8, 9]
- **VoCo** - crop-based contrastive learning for contextual position prediction [4, 11, 12]
- **Neuro-JEPA** - latent-predictive representation learning [2, 10]

The evaluated combinations are:

| Backbone | SSL objectives | Downstream domain |
| --- | --- | --- |
| UNet-B | AMAES, VoCo | Brain MRI and cardiac CT |
| ViT-Tiny | VoCo, Neuro-JEPA | Brain MRI |
| MultiModalUNetVAE | FOMO2JOMO | Brain MRI |

Each pretrained configuration is compared with an independently optimised,
architecture-matched model trained from scratch to estimate pretraining benefit
under the downstream adaptation protocol.

A single-model **nnU-Net** configuration is additionally used as a strong
task-specific supervised reference.

For the cardiac CT experiments reported, the controlled
comparison uses **UNet-B** with AMAES and VoCo pretraining, together with the
architecture-matched UNet-B model trained from scratch and nnU-Net.

<p align="center">
  <img src="docs/assets/ssl_objectives.png" width="100%" alt="Self-supervised pretraining objectives">
</p>

<p align="center">
  <em>Overview of the four self-supervised pretraining objectives evaluated in this study.</em>
</p>

---

## Project Structure

```text
.
├── artifacts/
│   ├── hp_search/          # Collected hyperparameter-search outputs and selected settings
│   ├── models/
│   │   ├── pretraining/    # SSL checkpoints
│   │   └── finetuning/     # Downstream checkpoints
│   ├── results/            # Held-out evaluation outputs
│   ├── splits/             # Dataset split files
│   ├── figures/            # Generated paper figures
│   ├── significance_tests/ # Paired tests, bootstrap CIs and descriptive statistics
│   ├── tables/             # Generated LaTeX tables
│   └── predictions/        # Locally generated segmentation predictions
│
├── slurm_scripts/          # SLURM scripts used for running experiments
│   ├── unet_b/
│   ├── vit_tiny/
│   ├── mmunetvae/
│   └── supervised/         # nnU-Net experiments
│
├── src/
│   ├── data/               # Dataset preprocessing, datasets and split generation
│   ├── eval/               # Evaluation metrics
│   ├── finetuning/         # Downstream training entry points
│   ├── hp_search/          # Hyperparameter optimisation
│   ├── inference/          # Held-out inference and evaluation
│   ├── models/             # SSL and downstream architectures
│   ├── pretraining/        # SSL pretraining entry points
│   ├── supervised/         # nnU-Net utilities
│   ├── utils/              # Shared utilities
│   └── visualisation/      # Figure-generation scripts
│
└── README.md
```

---

## Experimental Pipeline

The experiments follow the pipeline below:

1. Dataset preprocessing
2. Train/validation/test split generation
3. Self-supervised pretraining
4. Downstream hyperparameter search
5. Hyperparameter result collection and selection
6. Final downstream finetuning:
   - full-data experiments
   - reduced-label experiments
   - frozen-encoder ablations
7. Held-out inference and evaluation
8. Patient-level aggregation, paired statistical testing and bootstrap confidence intervals
9. Publication figures, LaTeX tables and descriptive cardiac subgroup analysis

---

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/M-Aaliyah/3d-brain-ssl.git
```

2. Navigate to the project directory:

```bash
cd 3d-brain-ssl
```

3. Create the Conda environment and install the required dependencies:

```bash
conda env create -f environment.yml
conda activate 3d-brain-ssl-env
```

4. Install Git LFS and download the available model checkpoints:

```bash
git lfs install
git lfs pull
```

5. Obtain the required datasets and configure their local paths.

Dataset paths used in the original experiments are specified in the relevant
configuration and SLURM scripts under:

```text
slurm_scripts/
```

These paths reflect the computing environment used during development and should
be modified as required when reproducing the experiments elsewhere.

---

## Datasets

| Dataset | Role | Partition sizes |
| --- | --- | --- |
| FOMO60K | MRI pretraining | 59,923 training / 605 validation volumes (standard split); FOMO2JOMO uses a separate 90/10 subject-level split |
| BraTS2023-MEN | MRI segmentation | 691 / 100 / 209 cases (660 / 94 / 190 patients) |
| AI-POD | CT pretraining | 60,662 training / 612 validation volumes |
| CARE-Whole Heart | CT segmentation | 42 / 6 / 12 cases |

We obtained the datasets from the following sources:

- **Brain MRI pretraining dataset:** FOMO60K was used from
  `/vol/biodata/data/FOMO25/fomo-60k` on the department machines. The public
  FOMO MRI dataset is available through the
  [FOMO-MRI Hugging Face repository](https://huggingface.co/datasets/FOMO-MRI/FOMO50K).
  The linked release is FOMO50K, not the original 60,528-volume FOMO60K snapshot
  used in this study; exact pretraining reproduction requires the original authorised dataset version.

- **Brain MRI downstream finetuning and evaluation dataset:** BraTS2023-MEN was
  used from `/vol/biodata/data/BraTS_2023_MEN/TrainData` on the department
  machines. The BraTS 2023 dataset is available through
  [Synapse](https://www.synapse.org/Synapse:syn51514106).

- **Cardiac CT pretraining dataset:** The private AI-POD cardiac CT collection used for the original experiments
  requires authorised access and is not distributed through this repository.
  Configure the local data path in the cardiac pretraining wrappers if you have access.
  Checkpoints pretrained on AI-POD, including downstream checkpoints derived from them,
  are not distributed pending collaborator approval.

- **Cardiac CT downstream finetuning and evaluation dataset:** CARE-Whole Heart is
  available from the
  [CARE 2026 Whole-Heart Challenge](https://zmic.org.cn/care_2026/track_wholeheart/).

---

## Reproducing the Experiments

<details>
<summary><strong>Click to expand full experiment reproduction instructions</strong></summary>

<br>

All commands should be run from the repository root:

```bash
cd /path/to/3d-brain-ssl
```

The SLURM scripts preserve the configurations and command-line arguments used for
the original experiments.

They are organised first by downstream architecture and then by SSL method or
`from_scratch`:

```text
slurm_scripts/
├── unet_b/
│   ├── amaes/
│   ├── voco/
│   └── from_scratch/
├── vit_tiny/
│   ├── voco/
│   ├── jepa/
│   └── from_scratch/
├── mmunetvae/
│   ├── fomo2jomo/
│   └── from_scratch/
└── supervised/
```

Script filenames indicate the experiment stage and dataset. In general:

- `pretrain` identifies SSL pretraining
- `hp_search` identifies downstream hyperparameter search
- `finetune` or `train_from_scratch` identifies final downstream training
- `label_eff`, `label_efficiency` or `labeleff` identifies reduced-label experiments
- `eval` identifies held-out evaluation
- `brats` or `brats_men` identifies BraTS2023-MEN
- `care` identifies CARE-Whole Heart
- `fomo60k` identifies brain MRI SSL pretraining
- `cardiac60k` identifies cardiac CT SSL pretraining

Scripts under `archive/` should be ignored for final-result reproduction.

For the cardiac CT experiments reported in the paper, use the experiment
scripts under:

```text
slurm_scripts/unet_b/amaes/
slurm_scripts/unet_b/voco/
slurm_scripts/unet_b/from_scratch/
slurm_scripts/supervised/
```

Additional ViT-Tiny CARE/Cardiac60k scripts correspond to exploratory experiments
and are not part of the final reported cardiac evaluation.

Where available, released finetuning checkpoints can be used to reproduce the
reported metrics without repeating pretraining or downstream training. In this
case, reproduction can begin from
[Held-Out Evaluation and Result Aggregation](#8-held-out-evaluation-and-result-aggregation).
AI-POD-derived finetuning checkpoints are withheld; their inference results cannot
be reproduced from the public checkpoints alone. Authorised evaluation CSVs can
still be used for the statistical analysis and quantitative figures.

---

### 1. Data Preparation and Dataset Splits

#### BraTS2023-MEN

BraTS preprocessing and split utilities are located under:

```text
src/data/brats_men/
```

The main files include:

```text
brats_men_config.py
preprocess_brats_men_yucca.py
create_splits.py
create_label_efficiency_splits.py
convert_to_nnunet.py
create_nnunet_imagesTs.py
create_nnunet_labelsTs.py
```

`create_splits.py` defines the primary downstream training, validation and test
splits, while `create_label_efficiency_splits.py` creates the nested reduced-data
training subsets used for the label-efficiency experiments.

The exact split files used for the paper are stored locally under:

```text
artifacts/splits/
```

These files should be reused for exact reproduction rather than generating new
random splits, particularly for the low-label experiments where changing the
patients in a subset can materially affect the result.

#### CARE-Whole Heart

CARE preprocessing and split utilities are located under:

```text
src/data/care_whole_heart/
```

The main files include:

```text
care_whole_heart_config.py
preprocess.py
create_splits.py
create_label_efficiency_splits.py
create_nnunet_dataset_care.py
```

As for BraTS2023-MEN, the supplied split files should be reused when reproducing
the reported experiments.

#### nnU-Net dataset preparation

BraTS and CARE are converted into the nnU-Net dataset format using the utilities
under the corresponding `src/data/` directories.

The repository then uses the standard `nnUNetv2_plan_and_preprocess` workflow.

The original cluster wrappers are:

```text
slurm_scripts/supervised/preprocess_nnunet_brats.sh
slurm_scripts/supervised/preprocess_nnunet_care.sh
```

These scripts configure the required:

```text
nnUNet_raw
nnUNet_preprocessed
nnUNet_results
```

environment variables and call `nnUNetv2_plan_and_preprocess` with dataset
integrity verification enabled.

Dataset IDs used in the original experiments are:

```text
BraTS2023-MEN:     Dataset 1
CARE-Whole Heart:  Dataset 2
```

The paths in these wrappers correspond to the original compute environment and
should be updated if running elsewhere.

---

### 2. Self-Supervised Pretraining

Self-supervised pretraining entry points are located under:

```text
src/pretraining/
├── pretrain_amaes.py
├── pretrain_fomo2jomo.py
├── pretrain_jepa.py
└── pretrain_voco.py
```

The corresponding cluster scripts can be found using:

```bash
find slurm_scripts -type f \
  -iname '*pretrain*' \
  ! -path '*/archive/*' | sort
```

For brain MRI pretraining, select the relevant scripts containing:

```text
fomo60k
```

The reported brain MRI pretraining experiments are located under:

```text
slurm_scripts/unet_b/amaes/
slurm_scripts/unet_b/voco/
slurm_scripts/vit_tiny/voco/
slurm_scripts/vit_tiny/jepa/
slurm_scripts/mmunetvae/fomo2jomo/
```

For the cardiac CT pretraining experiments reported in the paper, use:

```text
slurm_scripts/unet_b/amaes/pretrain_cardiac60k.sh
slurm_scripts/unet_b/voco/pretrain_cardiac60k.sh
```

The ViT-Tiny `pretrain_cardiac60k.sh` scripts are exploratory and are not part of
the final reported cardiac experiments.

A selected experiment can be submitted using:

```bash
sbatch <path-to-pretraining-script>
```

Final pretrained checkpoints associated with the reported experiments are organised under:

```text
artifacts/models/pretraining/
```

Available checkpoints allow downstream reproduction without repeating the
computationally expensive large-scale pretraining stage. AI-POD pretrained
checkpoints are withheld pending collaborator approval; reproducing these
experiments requires authorised access and local training or separately authorised weights.

---

### 3. Hyperparameter Search and Selection

Downstream hyperparameter search is implemented under:

```text
src/hp_search/
```

The main search entry points are:

```text
hp_search_unetb.py
hp_search_vit.py
hp_search_fomo2jomo.py
```

The corresponding SLURM scripts contain `hp_search` in their filename and can be
located using:

```bash
find slurm_scripts -type f \
  -iname '*hp_search*' \
  ! -path '*/archive/*' | sort
```

Select the relevant script according to:

1. architecture;
2. SSL method or `from_scratch`;
3. downstream dataset (`brats` or `care`).

For the reported CARE experiments, use the AMAES, VoCo and from-scratch UNet-B
searches rather than the exploratory ViT-Tiny CARE searches.

Architecture-matched models trained from random initialisation were
hyperparameter-optimised independently from their pretrained counterparts. This
avoids disadvantaging the from-scratch baseline by forcing it to use a
configuration selected for a pretrained model.

After all jobs belonging to a search have completed, the individual runs are
collected using:

```text
src/hp_search/collect_hp_results.py
```

The script aggregates the hyperparameter-search outputs so that the best
downstream configuration can be selected for final training.

Collected search outputs and selected settings are stored under:

```text
artifacts/hp_search/
```

For the reported experiments, these directories retain the collected
`results.json` and selected `best_config.json` files. The repository also uses
the generated search-space configuration files:

```text
artifacts/hp_search/hp_configs.json
artifacts/hp_search/hp_configs_vit.json
```

The typical sequence is therefore:

```text
Run hp_search SLURM script
        ↓
Wait for all search jobs to complete
        ↓
Run src/hp_search/collect_hp_results.py
        ↓
Select the best validation configuration
        ↓
Use the selected configuration for final finetuning
```

The command-line options accepted by the collection script can be inspected with:

```bash
python src/hp_search/collect_hp_results.py --help
```

The required collection arguments are `--search_dir` and `--output`, with
`--method` available as an optional argument.

---

### 4. Final Downstream Finetuning

The main downstream finetuning entry points are:

```text
src/finetuning/
├── finetune_unetb.py
├── finetune_vit.py
└── finetune_fomo2jomo.py
```

Final training scripts are located within the architecture and method directories
under `slurm_scripts/`.

Pretrained experiments generally contain `finetune` in the filename, while the
architecture-matched random-initialisation controls use names containing
`train_from_scratch`.

They can be found with:

```bash
find slurm_scripts -type f \
  \( -iname '*finetune*' -o -iname '*train_from_scratch*' \) \
  ! -path '*/archive/*' | sort
```

Select the required script according to the architecture, SSL method and
downstream dataset.

Scripts containing `brats` or `brats_men` correspond to the brain MRI experiments.

For the cardiac CT experiments reported in the paper, use the CARE scripts
under:

```text
slurm_scripts/unet_b/amaes/
slurm_scripts/unet_b/voco/
slurm_scripts/unet_b/from_scratch/
```

The CARE scripts under `slurm_scripts/vit_tiny/` correspond to exploratory
experiments and are not part of the final reported cardiac comparisons.

Final checkpoints are stored under:

```text
artifacts/models/finetuning/
```

---

### 5. Label-Efficiency Experiments

Label-efficiency experiments repeat downstream finetuning while progressively
reducing the amount of labelled training data.

For BraTS2023-MEN, the reported training-set sizes are:

```text
660 patients
330 patients
83 patients
8 patients
```

For CARE-Whole Heart, the reported training-set sizes are:

```text
42 cases
21 cases
6 cases
1 case
```

The relevant scripts contain `label_eff`, `label_efficiency` or `labeleff` in
their filename and can be located using:

```bash
find slurm_scripts -type f \
  \( -iname '*label_eff*' -o -iname '*labeleff*' \) \
  ! -path '*/archive/*' | sort
```

For the reported CARE label-efficiency experiments, use the corresponding
UNet-B AMAES, VoCo, from-scratch and nnU-Net scripts. ViT-Tiny CARE
label-efficiency scripts are exploratory.

The experiment otherwise follows the same finetuning procedure as the
corresponding full-data experiment, retaining the full-supervision hyperparameters and fixed
validation and test partitions. The budgets refer to labelled training data, not total annotations.

The exact reduced-data subsets stored under `artifacts/splits/` should be reused.
Generating a new subset would constitute a new experiment rather than an exact
reproduction of the reported result.

---

### 6. Frozen-Encoder Ablations

Frozen-encoder experiments use the same downstream finetuning pipeline but keep
the pretrained encoder fixed instead of updating it jointly with the segmentation
decoder.

This is controlled using the finetuning argument:

```text
--freeze_encoder
```

The frozen experiment therefore uses the same pretrained checkpoint, downstream
dataset and split as the corresponding fully finetuned model, with
`--freeze_encoder` added to the finetuning command. The paper reports this ablation
for brain MRI at 660 labelled patients; the newly initialised four-channel input
layers of UNet-B and ViT-Tiny are also frozen.

Some dedicated wrapper scripts also include `frozen` or `encoder_frozen` in their
names and can be found using:

```bash
find slurm_scripts -type f \
  -iname '*frozen*' \
  ! -path '*/archive/*' | sort
```

When reproducing a frozen-encoder experiment for which a dedicated wrapper is not
present, use the corresponding full-finetuning script and enable
`--freeze_encoder`.

---

### 7. nnU-Net Supervised Reference

nnU-Net is used as a strong task-specific supervised model for comparison
with the pretrained and architecture-matched from-scratch models.

The experiments follow the standard nnU-Net v2 workflow described in the official
nnU-Net repository documentation for dataset planning, preprocessing, training
and prediction [6, 7].

For the main reported comparisons, a **single model from a single fold** is used
rather than a five-model ensemble.

#### Custom training-budget variants

Custom nnU-Net trainer classes are provided in:

```text
src/supervised/nnunet_all_trainers.py
```

They modify the standard nnU-Net training length so that the supervised reference
uses a training budget comparable to the downstream finetuning experiments used
for the other models.

The custom trainers set the training length to 150 epochs, while retaining nnU-Net's default 250 training iterations per epoch and 50 validation iterations per epoch.

Before training, the custom trainer module must be installed into the
`nnunetv2` trainer variants directory.

For example:

```bash
cp src/supervised/nnunet_all_trainers.py \
$(python -c "import nnunetv2, os; print(os.path.join(os.path.dirname(nnunetv2.__file__), 'training/nnUNetTrainer/variants/training_length/'))")
```

This only needs to be performed once for a given environment.

The custom trainer classes include:

```text
nnUNetTrainer_150epochs
nnUNetTrainer_150epochs_SingleFold

# For BraTS2023-MEN
nnUNetTrainer_150epochs_LabelEff_330
nnUNetTrainer_150epochs_LabelEff_83
nnUNetTrainer_150epochs_LabelEff_8

# For CARE-Whole Heart
nnUNetTrainer_150epochs_CARE_LabelEff_21
nnUNetTrainer_150epochs_CARE_LabelEff_6
nnUNetTrainer_150epochs_CARE_LabelEff_1
```

The corresponding dataset subsets are determined using the experiment split
configuration rather than by changing the held-out test data.

#### nnU-Net experiment scripts

The final single-fold supervised experiments are located under:

```text
slurm_scripts/supervised/nnunet_150epochs_1fold/
```

This directory contains the fold-0 training scripts and the prediction scripts
used for the full-data BraTS and CARE experiments.

Reduced-label training experiments are located under:

```text
slurm_scripts/supervised/nnunet_150epochs_1fold_label_eff/
```

The workflow follows the usual nnU-Net sequence:

```text
Convert dataset to nnU-Net format
        ↓
nnUNetv2_plan_and_preprocess
        ↓
Train fold 0 using the custom 150-epoch trainer
        ↓
Run nnU-Net prediction using the selected checkpoint
        ↓
Evaluate predictions using the same project metrics as the SSL models
```

---

### 8. Held-Out Evaluation and Result Aggregation

After downstream training has completed, run the corresponding evaluation
workflow.

For the SSL models and architecture-matched from-scratch baselines, evaluation
wrappers generally contain `eval` in their filename and can be located using:

```bash
find slurm_scripts -type f \
  -iname '*eval*' \
  ! -path '*/archive/*' | sort
```

Select the script matching:

1. architecture;
2. SSL method or from-scratch baseline;
3. downstream dataset;
4. full-data, reduced-label or frozen-encoder experiment.

For nnU-Net, prediction is first performed using the corresponding
`predict_nnunet_*` wrapper. BraTS has a dedicated final evaluation wrapper, while
CARE nnU-Net predictions are evaluated using the project inference utility
described below.

The main inference implementations are under:

```text
src/inference/
```

For BraTS2023-MEN:

```text
eval_brats_men_unetb.py
eval_brats_men_vit.py
eval_brats_men_fomo2jomo.py
```

For CARE-Whole Heart:

```text
eval_care_unetb.py
eval_care_vit.py
eval_care_nnunet.py
```

Metric computation is implemented under:

```text
src/eval/
```

with the main evaluation utilities:

```text
brats_men_metrics.py
care_metrics.py
evaluate_brats_men.py
evaluate_care.py
```

The reported metrics are Dice and HD95. BraTS2023-MEN is evaluated using both
voxel-wise and lesion-wise variants of these metrics, whereas CARE-Whole Heart uses only the voxel-wise metrics.

#### Aggregating results over held-out cases

Once an evaluation job has produced the per-case results, statistics across the
held-out test set are calculated using:

```text
BraTS2023-MEN:
src/inference/calculate_std_cases.py

CARE-Whole Heart:
src/inference/calculate_std_cases_care.py
```

The intended sequence is:

```text
Run the matching evaluation workflow
        ↓
Generate per-case evaluation outputs
        ↓
Run calculate_std_cases.py or calculate_std_cases_care.py
        ↓
Obtain case-level summary statistics
```

The evaluation outputs are stored under:

```text
artifacts/results/
```

The paper-specific result directories can be used to check the expected metric values.

---

For the paper, use the patient-level aggregation in [Statistical Analysis](#9-statistical-analysis)
as the authoritative source for means, standard deviations, confidence intervals and significance
markers. The earlier case-level summary utilities above are not a substitute for the paper's
patient-level analysis: BraTS imaging sessions belonging to the same patient are averaged first.

</details>

---

### 9. Statistical Analysis

The paper's statistical analysis is implemented in `src/inference/significance_tests.py`.
It runs on CPU, using existing held-out evaluation CSVs; no training or inference is required.
Run the commands below from the repository root with the Conda environment activated.

**Inputs.** The expected directory is `artifacts/results/`, with the experiment-specific paths defined
in `brain_path()`, `heart_path()` and `frozen_path()` in the script. Each BraTS experiment must
contain `brats_men_metrics.csv` with 209 test imaging cases, corresponding to 190 patients,
and each CARE experiment must contain `care_metrics.csv` with 12 test cases and seven structures.
The script verifies consistent cases, complete labels, finite metric values and unique case/label
pairs across all configurations, including nnU-Net and the frozen-encoder experiments.

First validate the inputs (writes `input_audit.csv`):

```bash
python src/inference/significance_tests.py --check-only
```

Reproduce the analysis settings reported in the paper:

```bash
python src/inference/significance_tests.py \
    --root artifacts/results \
    --output artifacts/significance_tests \
    --bootstrap 10000 \
    --seed 42 \
    --correction none
```

Repeated BraTS sessions are averaged within each patient and macro-average metrics are then
computed with equal weight across tumour regions or cardiac structures. The paired tests are
two-sided t-tests of patient-level differences. Pointwise 95% confidence intervals are obtained
from 10,000 paired patient-level bootstrap resamples. Positive gains indicate higher Dice or
lower HD95; the latter is expressed in mm. Nominal significance is defined by unadjusted
$p<0.05$; individual findings should be interpreted as exploratory. The inference is conditional
on the fixed trained models and training subsets, not variability across training seeds.

| Research question / analysis | Statistical comparison |
| --- | --- |
| RQ1 | Architecture-matched SSL versus scratch at full brain MRI supervision |
| RQ2 | VoCo versus AMAES (UNet-B); VoCo versus Neuro-JEPA (ViT-Tiny); VoCo gain on ViT-Tiny versus UNet-B |
| RQ3 | Architecture-matched SSL versus scratch at all brain training budgets; gain at 8 minus gain at 660 patients |
| RQ4 | Architecture-matched SSL versus scratch at all four CARE training budgets |
| Encoder adaptation | Full finetuning versus frozen encoder at 660 brain training patients |

The script writes 560 planned tests (128 core macro-average comparisons) and descriptive statistics.
`nnU-Net` is included as a descriptive supervised reference, not as the comparator in the paired SSL tests.

| Output in `artifacts/significance_tests/` | Contents |
| --- | --- |
| `analysis_settings.json` | Test, correction, alpha, bootstrap seed and package versions |
| `input_audit.csv` | Input inventory and sample sizes |
| `all_tests.csv` | All paired contrasts, gains, confidence intervals and p-values |
| `core_tests.csv` | Core comparisons |
| `significant_tests.csv` | Comparisons meeting the selected significance threshold |
| `model_scores.csv` | Absolute descriptive scores and confidence intervals |
| `appendix_scores.csv` | Absolute scores with matched-scratch significance annotations |
| `ablation_scores.csv` | Frozen and fully finetuned scores with ablation annotations |
| `family_summary.csv` | Counts of tests and significant comparisons by correction family |

Optional sensitivity analyses use Holm adjustment within the implemented comparison families.
Write these to a **separate** directory to avoid overwriting the paper's unadjusted results:

```bash
python src/inference/significance_tests.py \
    --correction budget --output artifacts/significance_tests_holm_budget

python src/inference/significance_tests.py \
    --correction rq --output artifacts/significance_tests_holm_rq
```

The `budget` option separates matched-scratch comparisons by training budget; the `rq` option
separates the brain full- and reduced-supervision matched-scratch comparisons. Both retain
separate families by dataset, comparison type and macro/structure scope. Neither adjusts
confidence intervals nor provides study-wide family-wise error control.

---

### 10. Publication Figures

#### Quantitative figures

Generate the quantitative figures after completing Section 9. The script
`src/visualisation/make_overview_plots.py` reads `all_tests.csv` and `model_scores.csv`
from the statistical output directory.

```bash
python src/visualisation/make_overview_plots.py \
    --stats artifacts/significance_tests \
    --output artifacts/figures/significance_plots \
    --format both
```

Selected output filenames used in the manuscript (PDF; PNG counterparts are also generated):

| Figure | Filename |
| --- | --- |
| Brain MRI full-supervision gains (macro and tumour regions) | `fig2_brats_combined_gains.pdf` |
| Direct objective and architecture contrasts | `fig3_brats_rq2_direct_contrasts.pdf` |
| Brain MRI label efficiency | `fig3_brats_absolute_bars_no_asterisks.pdf` |
| Change in gains between 8 and 660 patients | `appendix_gain_change_8_vs_660.pdf` |
| Cardiac CT label efficiency | `fig4_care_absolute_bars_no_asterisks.pdf` |
| Full-finetuning versus frozen-encoder gains | `appendix_finetuning_gains.pdf` |

The script also generates region-specific brain plots, alternative bar/curve plots and versions
with and without significance asterisks where supported. Both versions use identical estimates and
confidence intervals. `--format pdf` or `--format png` generates only the requested format.

For targeted regeneration:

```bash
# Only gain-change and encoder-adaptation contrasts
python src/visualisation/make_overview_plots.py \
    --only-appendix-contrasts --format both

# Only cardiac CT absolute label-efficiency bars
python src/visualisation/make_overview_plots.py \
    --only-care-absolute-bars --format both

# Include additional exploratory cardiac structure plots
python src/visualisation/make_overview_plots.py \
    --cardiac-structures --format both
```

#### Qualitative segmentation figures

`src/visualisation/make_qualitative_figs.py` uses stored predictions, ground-truth masks,
source images and official evaluation CSVs. It does not run training or inference. Generate
predictions first using Section 8 if they are not already available locally.

Run from the repository root. The default CARE image path is specific to the original cluster;
set `--care-data` to your own preprocessed CARE directory. The original prediction paths are
specified in `paths()` in the script. Where predictions are not distributed, regenerate them
locally using the held-out evaluation workflow.

Main-paper MRI/CT comparison (83 labelled MRI training patients and 6 labelled cardiac CT cases):

```bash
python -u src/visualisation/make_qualitative_figs.py \
    --mode combined \
    --brain-budget 83 --care-budget 6 \
    --care-data /path/to/care-preprocessed/CARE \
    --format both \
    --output artifacts/figures/qualitative_figures
```

Appendix figures (MRI at 660 and 8 patients, cardiac CT at 42 and 1 cases):

```bash
python -u src/visualisation/make_qualitative_figs.py \
    --mode appendix \
    --care-data /path/to/care-preprocessed/CARE \
    --format both \
    --output artifacts/figures/qualitative_figures
```

| Mode | Output / purpose |
| --- | --- |
| `combined` | `qualitative_main_mri_ct_83_6` (default budgets) |
| `appendix` | All brain and cardiac appendix panels |
| `brain-appendix` | All six brain appendix panels |
| `unet-appendix`, `vit-appendix`, `mmunet-appendix` | Both budgets for one brain architecture |
| `unet-660`, `unet-8`, `vit-660`, `vit-8`, `mmunet-660`, `mmunet-8` | Individual brain appendix panels |
| `care`, `care-42`, `care-1` | Both or individual cardiac appendix panels |
| `rq123` | Additional VoCo brain comparison (660 and 8 patients; not required for the current main figure) |
| `all` | All figure modes, including additional/legacy comparisons |

The appendix output stems are `appendix_qualitative_brain_{unet,vit,mmunet}_{660,8}`
and `appendix_qualitative_care_{42,1}`. The script also saves case-selection information,
figure manifests and panel score CSVs. Use these to verify the selected cases, slices, alignment
and official metric annotations. Brain MRI annotations include voxel-wise and lesion-wise Dice
and HD95; cardiac annotations are voxel-wise. Scores are full-volume metrics, not slice metrics.
Automatic case selection uses representative cohort performance and ground-truth visibility;
manual selection is explicitly recorded when using case overrides. The default MRI visibility
thresholds are 30 pixels and 15% of tumour area per exclusive class on the selected slice.

Useful path and selection options:

| Option | Purpose |
| --- | --- |
| `--root` | Repository root (default: current working directory) |
| `--results-root` | Official evaluation CSV root (default: `artifacts/results`) |
| `--paths-json` | Prediction directory overrides, keyed e.g. `brain660.us`, `brain8.ua`, `care42.nn` |
| `--metrics-json` | Official metric CSV overrides, keyed e.g. `brain83.us`, `care6.nn` |
| `--brain-nnunet-main`, `--care-nnunet-main` | nnU-Net prediction directories for the combined budgets |
| `--brain-nnunet-low`, `--care-nnunet-low` | nnU-Net prediction directories for the 8-patient / 1-case panels |
| `--brain-case`, `--mmunet-case`, `--care-case`, `--rq123-case` | Optional manual case selection |
| `--brain-min-class-pixels`, `--brain-min-class-fraction` | MRI ground-truth visibility thresholds |
| `--no-nnunet-main`, `--no-scores` | Optional presentation variants, not the reported paper setting |

For the paper figures, keep the default strict completeness/alignment checks and score annotations.
Use `--help` to inspect all options. Do not use `--allow-incomplete` for exact reproduction.

---

### 11. Appendix Tables

Generate the six main quantitative LaTeX tables after Section 9:

```bash
python src/visualisation/make_results_tables.py \
    --statistics artifacts/significance_tests \
    --output artifacts/tables/significance_tables
```

| Generated file | Contents |
| --- | --- |
| `brats_voxelwise_results.tex` | Voxel-wise brain MRI results, all budgets |
| `brats_lesionwise_results.tex` | Lesion-wise brain MRI results, all budgets |
| `brats_voxelwise_ablation.tex` | Voxel-wise frozen versus fully finetuned results |
| `brats_lesionwise_ablation.tex` | Lesion-wise frozen versus fully finetuned results |
| `care_dice.tex` | Cardiac CT Dice, all structures and budgets |
| `care_hd95.tex` | Cardiac CT HD95, all structures and budgets |

The generator validates the sample sizes and significance markers against `analysis_settings.json`.
The default shows region/structure-level and macro-average significance markers; add
`--macro-only-stars` for an alternative presentation. The tables use patient-level mean ± sample
standard deviation and preserve the LaTeX labels used for cross-referencing in the manuscript.
Include the generated files in the manuscript using `\input{...}` (requires `booktabs` and
`adjustbox`). The manuscript may use renamed copies of these generated files.
The CARE site-stratified table is generated separately in Section 12.

---

### 12. Cardiac Structure and Site-Stratified Analysis

`src/inference/care_stratified_analysis.py` generates descriptive analyses across all 16 CARE
model/budget configurations, using the existing case-level metrics. No subgroup significance tests
are performed.

Generate the structure-level summaries and heatmaps:

```bash
python src/inference/care_stratified_analysis.py \
    --root artifacts/results \
    --output artifacts/figures/plots \
    --format both
```

The script creates `care_site_map_template.csv` if absent. Fill the `Case,Site` mapping with
**verified** acquisition-site assignments, using the anonymised labels A, B and G (four test cases
per site). Do not infer sites from case prefixes. The blank template is not a valid site map until
completed. If the verified map is not available for sharing, site-stratified reproduction requires
access to the authorised metadata.

Generate the site-stratified figures using the completed map. The following commands keep the
original map location but put the figures in the paper figure directory:

```bash
python src/inference/care_stratified_analysis.py \
    --root artifacts/results \
    --site-map artifacts/figures/plots/care_site_map_template.csv \
    --output artifacts/figures/significance_plots \
    --format both
```

Key outputs include `appendix_care_site_all_budgets_absolute.pdf`,
`appendix_care_site_all_budgets_gain.pdf`, `care_stratified_site_case_scores.csv`,
`care_stratified_site_summary.csv` and the structure difficulty and summary CSVs/heatmaps.
Site averages are computed after macro-averaging the seven structures within each case.
There are only four held-out cases per site; results are exploratory and not external-site validation.

Generate the compact site-stratified appendix table used in the paper:

```bash
python src/visualisation/make_care_site_tables.py \
    --root artifacts/results \
    --site-map artifacts/figures/plots/care_site_map_template.csv \
    --output artifacts/tables/significance_tables \
    --macro-only
```

This writes `care_site_all_budgets.tex`. Omit `--macro-only` to generate six additional
site-specific Dice/HD95 structure tables. Alternatively, pass `--case-scores` with the
previously generated `care_stratified_site_case_scores.csv` to generate only the macro table.
Both routes require the verified site map.

**Optional exploratory analyses.** A previously generated structure summary can be plotted
without raw results using `--structure-summary`. To investigate physical structure volume,
provide both `--mask-map` (CSV with `Case,Mask` ground-truth NIfTI paths) and `--label-map`
(JSON mapping MYO, LA, LV, RA, RV, AO and PA to the verified integer labels). This optional
volume analysis is not required for reproduction of the reported paper results.

---

## Model Checkpoints and Results

Pretraining and finetuning checkpoints associated with the reported experiments
are organised under (subject to release availability):

```text
artifacts/models/
├── pretraining/
└── finetuning/
```

Large `.ckpt` files released through the repository are managed using Git LFS.

Checkpoints pretrained on the private AI-POD cardiac CT dataset, including
downstream checkpoints initialised from those weights, are currently withheld
pending collaborator approval. The corresponding training configurations,
implementation details and authorised evaluation results are provided to support
reproducibility. Release of these checkpoints is subject to the necessary permissions.

The corresponding finetuning directories also retain `hparams.yaml` files where
generated by the downstream training framework.

Collected hyperparameter-search results and selected configurations are stored
under:

```text
artifacts/hp_search/
```

For the reported searches, these include `results.json` and `best_config.json`
files.

The held-out evaluation outputs used for the paper are organised under:

```text
artifacts/results/
```

These include per-case metric files and summary files. The paper uses the
patient-level aggregates generated in Section 9.

---

## Reproducibility and Availability

- **Code and configurations:** the training, evaluation and analysis entry points are documented above.
- **Dependencies:** install using `environment.yml`. For exact reproduction, use the recorded package versions from the experimental environment if supplied. The analysis writes NumPy, pandas and SciPy versions to `analysis_settings.json`. Record the full environment, CUDA and GPU details when repeating the experiments.
- **Data:** BraTS2023-MEN, CARE-Whole Heart and the public FOMO release are accessible subject to their respective terms; the original FOMO60K snapshot differs from the current FOMO50K release. AI-POD is private, so exact cardiac pretraining requires authorised access.
- **Artifacts:** Authorised model checkpoints, dataset splits, evaluation metrics and figures are provided where available. AI-POD pretrained and derived downstream checkpoints are withheld pending collaborator approval. Raw medical images are not distributed here. Qualitative reproduction requires local access to images, masks and predictions; regeneration of AI-POD-derived predictions requires authorised weights or training.
- **Licence:** The original research code is released under the [MIT License](LICENSE). Third-party code, datasets and checkpoints remain subject to their applicable licences and redistribution permissions.

---

## Licence

The original research code is licensed under the [MIT License](LICENSE).
Third-party code and adapted implementations remain subject to their applicable
licences and copyright notices. The MIT licence applies to original software
only, not datasets or model checkpoints, which are subject to their own terms
and redistribution permissions.

---

## References

[1] Munk A and Ambsdorf J. FOMO25 Challenge Codebase. GitHub. [Code]. 2025. Available
from: https://github.com/fomo25/baseline-codebase

[2] Huang H, Chen L, Chen J, Hyun J, Loftus JR, Melmed K, et al. Neuro-JEPA: Learning
Sparse Latent Predictive Foundation Model for Multimodal Neuroimaging. GitHub. [Code]. 2026. Available from: https://github.com/NYUMedML/Neuro-JEPA

[3] Gordaliza PM, Banus J, Gérin B, Wynen M, Molchanova N, Richiardi J, et al. FOMO25
Challenge Code Team: FOMO2JOMO. GitHub. [Code]. 2025. Available from: https://github.com/jbanusco/fomo25

[4] Wu L, Zhuang J, and Chen H. VoCo. GitHub. [Code]. 2025. Available from: https://github.com/Luffy03/VoCo

[5] Saluja R and Chung V. BraTS 2023 Lesion-Wise Performance Metrics for Segmentation
Challenges. GitHub. [Code]. 2023. Available from: https://github.com/rachitsaluja/BraTS-2023-Metrics

[6] Isensee F, Jaeger PF, Kohl SA, Petersen J, and Maier-Hein KH. nnU-Net. GitHub. [Code]. 2021. Available from: https://github.com/MIC-DKFZ/nnUNet/

[7] Isensee F, Jaeger PF, Kohl SA, Petersen J, and Maier-Hein KH. nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. Nature Methods 2021;18(2):203–11. doi: 10.1038/s41592-020-01008-z

[8] Llambias SN, Machnio J, Munk A, Ambsdorf J, Nielsen M, and Ghazi MM. Yucca: A Deep Learning Framework For Medical Image Analysis. arXiv 2024. [Preprint]. Version 1. doi: 10.48550/arXiv.2407.19888

[9] Munk A, Ambsdorf J, Llambias S, and Nielsen M. AMAES: Augmented Masked Autoencoder Pretraining on Public Brain MRI Data for 3D-Native Segmentation. arXiv 2024. [Preprint]. Version 2. doi: 10.48550/arXiv.2408.00640

[10] Huang H, Chen L, Chen J, Hyun J, Loftus JR, Melmed K, et al. Learning Sparse Latent Predictive Foundation Model for Multimodal Neuroimaging. arXiv 2026. [Preprint]. Version 3. doi: 10.48550/arXiv.2606.14957

[11] Wu L, Zhuang J, and Chen H. Large-Scale 3D Medical Image Pre-training with Geometric Context Priors. IEEE Transactions on Pattern Analysis and Machine Intelligence 2026;48(3):3801–18. doi: 10.1109/TPAMI.2025.3639593

[12] Wu L, Zhuang J, and Chen H. VoCo: A Simple-Yet-Effective Volume Contrastive Learning Framework for 3D Medical Image Analysis. In: 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). Seattle, WA, USA: IEEE, 2024 p. 22873–82. doi: 10.1109/CVPR52733.2024.02158
