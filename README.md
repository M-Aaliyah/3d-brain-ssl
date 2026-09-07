# Self-Supervised Pretraining for 3D Medical Image Analysis

**MSc Individual Project - Imperial College London**

This repository contains the code, experiment configurations, dataset splits,
selected hyperparameter-search outputs, model checkpoints, evaluation scripts and
visualisation utilities used for the project *Self-Supervised Pretraining for 3D Medical Image Analysis*
by Aaliyah Merchant.

The study investigates when large-scale self-supervised learning (SSL) provides
measurable benefits for 3D medical image segmentation. Experiments compare
multiple SSL objectives using architecture-matched models trained from random
initialisation, different amounts of labelled downstream data, frozen and fully
finetuned encoder adaptation strategies, with two medical imaging domains.

---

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
  - [9. Visualisation](#9-visualisation)
- [Model Checkpoints and Results](#model-checkpoints-and-results)
- [References](#references)

---

## Overview

The primary downstream task is **brain MRI segmentation** using BraTS2023-MEN.

A second set of experiments evaluates **whole-heart segmentation from cardiac CT**
using CARE-Whole Heart data to examine whether the main findings generalise when
changing anatomy and imaging modality.

The SSL approaches evaluated are:

- **AMAES** - masked reconstruction pretraining [1, 8, 9]
- **FOMO2JOMO** - disentangled cross-contrast reconstruction [3, 8, 9]
- **VoCo** - crop-based contrastive learning for contextual position prediction [4, 11, 12]
- **Neuro-JEPA** - latent-predictive representation learning [2, 10]

The principal downstream architectures are:

- **UNet-B**
- **ViT-Tiny**
- **MultiModalUNetVAE**

Architecture-matched models trained from scratch are used to isolate the effect of
SSL pretraining.

A single-model **nnU-Net** configuration is additionally used as a strong
task-specific supervised reference.

For the cardiac CT experiments reported, the controlled
comparison uses **UNet-B** with AMAES and VoCo pretraining, together with the
architecture-matched UNet-B model trained from scratch and nnU-Net.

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
│   └── figures/            # Generated report figures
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
8. Result aggregation and visualisation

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

4. Install Git LFS and download the model checkpoints:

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

We obtained the datasets from the following sources:

- **Brain MRI pretraining dataset:** FOMO60K was used from
  `/vol/biodata/data/FOMO25/fomo-60k` on the department machines. The public
  FOMO MRI dataset is available through the
  [FOMO-MRI Hugging Face repository](https://huggingface.co/datasets/FOMO-MRI/FOMO50K).

- **Brain MRI downstream finetuning and evaluation dataset:** BraTS2023-MEN was
  used from `/vol/biodata/data/BraTS_2023_MEN/TrainData` on the department
  machines. The BraTS 2023 dataset is available through
  [Synapse](https://www.synapse.org/Synapse:syn51514106).

- **Cardiac CT pretraining dataset:** The internal cardiac dataset used for the
  original experiments is located at
  `/vol/biodata/projects/aipod_October2025/studies_nifti_resampled` on the
  department machines and requires authorised access.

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

For the cardiac CT experiments reported in the dissertation, use the experiment
scripts under:

```text
slurm_scripts/unet_b/amaes/
slurm_scripts/unet_b/voco/
slurm_scripts/unet_b/from_scratch/
slurm_scripts/supervised/
```

Additional ViT-Tiny CARE/Cardiac60k scripts correspond to exploratory experiments
and are not part of the final reported cardiac evaluation.

The released finetuning checkpoints can also be used to reproduce the reported
metrics directly without repeating pretraining or downstream training. In this
case, reproduction can begin from
[Held-Out Evaluation and Result Aggregation](#8-held-out-evaluation-and-result-aggregation).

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

The exact split files used for the dissertation are retained under:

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

For the cardiac CT pretraining experiments reported in the dissertation, use:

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

Final pretrained checkpoints associated with the reported experiments are also
provided under:

```text
artifacts/models/pretraining/
```

These checkpoints allow downstream reproduction without repeating the
computationally expensive large-scale pretraining stage.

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
`results.json` and selected `best_config.json` files. The repository also retains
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

For the cardiac CT experiments reported in the dissertation, use the CARE scripts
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
corresponding full-data experiment.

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
`--freeze_encoder` added to the finetuning command.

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
Obtain the final mean ± standard deviation statistics
```

The final outputs are stored under:

```text
artifacts/results/
```

The released result directories correspond to the experiments reported in the
project report and can be used to check the expected metric values.

---

### 9. Visualisation

Visualisation scripts are located under:

```text
src/visualisation/
```

The main scripts are:

```text
make_brain_segmentation_panel.py
make_cardiac_segmentation_panel.py
make_label_eff_plots.py
```

These scripts use saved experiment outputs to generate the label-efficiency plots
and qualitative segmentation comparisons used in the dissertation.

Generated figures are stored under:

```text
artifacts/figures/
```

</details>

---

## Model Checkpoints and Results

Pretraining and finetuning checkpoints associated with the reported experiments
are stored under:

```text
artifacts/models/
├── pretraining/
└── finetuning/
```

Large `.ckpt` files released through the repository are managed using Git LFS.

The corresponding finetuning directories also retain `hparams.yaml` files where
generated by the downstream training framework.

Collected hyperparameter-search results and selected configurations are stored
under:

```text
artifacts/hp_search/
```

For the reported searches, these include `results.json` and `best_config.json`
files.

The held-out evaluation outputs included in the report are stored under:

```text
artifacts/results/
```

These include per-case metric files, summary files and the aggregated statistics
used to produce the results in the report.

---

## References

[1] Asbjørn Munk and Jakob Ambsdorf. FOMO25 Challenge Codebase. GitHub, 2025. URL
https://github.com/fomo25/baseline-codebase. [Code].

[2] Haoxu Huang, Long Chen, Jingyun Chen, Jinu Hyun, James Ryan Loftus, Kara Melmed,
et al. Neuro-JEPA: Learning Sparse Latent Predictive Foundation Model for Multimodal
Neuroimaging. GitHub, 2026. URL https://github.com/NYUMedML/Neuro-JEPA. [Code].

[3] Pedro M. Gordaliza, Jaume Banus, Benoît Gérin, Maxence Wynen, Nataliia Molchanova,
Jonas Richiardi, et al. FOMO25 Challenge Code Team: FOMO2JOMO. GitHub, 2025.
URL https://github.com/jbanusco/fomo25. [Code].

[4] Linshan Wu, Jiaxin Zhuang, and Hao Chen. VoCo. GitHub, 2025. URL https://github.com/Luffy03/VoCo. [Code].

[5] Rachit Saluja and Verena Chung. BraTS 2023 Lesion-Wise Performance Metrics for
Segmentation Challenges. GitHub, 2023. URL https://github.com/rachitsaluja/BraTS-2023-Metrics. [Code].

[6] Fabian Isensee, Paul F Jaeger, Simon AA Kohl, Jens Petersen, and Klaus H Maier-Hein.
nnU-Net. GitHub, 2021. URL https://github.com/MIC-DKFZ/nnUNet/. [Code].

[7] Fabian Isensee, Paul F Jaeger, Simon AA Kohl, Jens Petersen, and Klaus H Maier-Hein.
nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.
Nature methods, 18(2):203–211, 2021. doi: 10.1038/s41592-020-01008-z.

[8] Sebastian Nørgaard Llambias, Julia Machnio, Asbjørn Munk, Jakob Ambsdorf, Mads
Nielsen, and Mostafa Mehdipour Ghazi. Yucca: A Deep Learning Framework For Medical Image Analysis. arXiv, 2024. doi: 10.48550/arXiv.2407.19888. [Preprint]. Version 1.

[9] Asbjørn Munk, Jakob Ambsdorf, Sebastian Llambias, and Mads Nielsen. AMAES: Aug-
mented Masked Autoencoder Pretraining on Public Brain MRI Data for 3D-Native Segmentation. MICCAI Workshop on Advancing Data Solutions in Medical Imaging AI (ADSMI
2024), 2024. doi: 10.48550/arXiv.2408.00640.

[10] Haoxu Huang, Long Chen, Jingyun Chen, Jinu Hyun, James Ryan Loftus, Kara Melmed,
et al. Learning Sparse Latent Predictive Foundation Model for Multimodal Neuroimaging.
arXiv, 2026. doi: 10.48550/arXiv.2606.14957. [Preprint]. Version 3.

[11] Linshan Wu, Jiaxin Zhuang, and Hao Chen. Large-Scale 3D Medical Image Pre-training
with Geometric Context Priors. IEEE Transactions on Pattern Analysis and Machine Intelligence, 48(03):3801–3818, 2026. ISSN 1939-3539. doi: 10.1109/TPAMI.2025.3639593.

[12] Linshan Wu, Jiaxin Zhuang, and Hao Chen. VoCo: A Simple-Yet-Effective Volume Contrastive Learning Framework for 3D Medical Image Analysis. In 2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pages 22873–22882, Seattle,
WA, USA, 2024. IEEE.