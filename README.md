# Self-Supervised Pre-Training for 3D Medical Image Analysis

**MSc Individual Project - Imperial College London**

This repository contains the code, experiment configurations, hyperparameter-search outputs, model 
checkpoints, evaluation scripts and visualisation utilities used for the project "Self-Supervised 
Pre-Training for 3D Medical Image Analysis" by Aaliyah Merchant.

Experiments compare multiple self-supervised learning (SSL) objectives under
architecture-matched controls, different amounts of labelled downstream data,
frozen and fully finetuned encoder adaptations, and two medical imaging domains.

---

## Overview

The primary downstream task is **brain MRI segmentation** using
BraTS2023-MEN.

A second set of experiments evaluates **whole-heart segmentation from cardiac CT**
using CARE-Whole Heart data to examine whether the main findings persist after changing
anatomy and imaging modality.

The SSL approaches evaluated are:

- **AMAES** — masked reconstruction pretraining [1]
- **FOMO2JOMO** — cross-contrast reconstruction [3]
- **VoCo** — spatial/contextual representation learning [4]
- **Neuro-JEPA** — latent-predictive representation learning [2]

The principal downstream architectures are:

- **UNet-B**
- **ViT-Tiny**
- **MultiModalUNetVAE**

Architecture-matched models trained from scratch are used to isolate the effect of
SSL pretraining.

A single-model **nnU-Net** configuration is additionally used as a strong
task-specific supervised reference.

---

## Repository Structure

```text
.
├── artifacts/
│   ├── hp_search/          # Hyperparameter search summaries and selected configurations
│   ├── models/             # Pretraining and finetuning checkpoints
│   ├── results/            # Evaluation outputs
│   ├── splits/             # Dataset splits
│   └── figures/            # Generated figures for the report
│
├── slurm_scripts/          # SLURM scripts used during experimentation
│
├── src/
│   ├── data/               # Dataset preparation and datamodules
│   ├── eval/               # Evaluation metrics
│   ├── finetuning/         # Downstream finetuning
│   ├── hp_search/          # Hyperparameter optimisation for finetuning
│   ├── inference/          # Inference and evaluation scripts
│   ├── models/             # Architectures
│   ├── pretraining/        # Self-supervised pretraining
│   ├── supervised/         # Utilities for the nnU-Net
│   ├── utils/              # Shared utilities
│   └── visualisation/      # Scripts for visualising results and generating figures
│
└── README.md
```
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

Dataset paths used in the original experiments are specified in the relevant configuration and SLURM scripts under:

```text
slurm_scripts/
```

These paths reflect the computing environment used during development and should be modified as required when reproducing the experiments elsewhere.

We obtained the datasets from the following sources:
- **Brain MRI pretraining dataset:** FOMO60K was used from `/vol/biodata/data/FOMO25/fomo-60k` on the department machines. The FOMO25 Challenge also makes it available at https://huggingface.co/datasets/FOMO-MRI/FOMO50K.

- **Brain MRI downstream finetuning and evaluation dataset:** BraTS2023-MEN was used from `/vol/biodata/data/BraTS_2023_MEN/TrainData` on the department machines. The BraTS 2023 Challenge also makes it available at https://www.synapse.org/Synapse:syn51514106.

- **Cardiac CT pretraining dataset:** This internal cardiac dataset can be found at `/vol/biodata/projects/aipod_October2025/studies_nifti_resampled` on the department machines.

- **Cardiac CT downstream finetuning and evaluation dataset:** CARE-Whole Heart can be found at https://zmic.org.cn/care_2026/track_wholeheart/.

---

## Model Checkpoints

Final pretraining and finetuning checkpoints associated with the reported experiments are stored under:

```text
artifacts/models/
├── pretraining/
└── finetuning/
```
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

[4] Linshan Wu, Jiaxin Zhuang, and Hao Chen. VoCo. GitHub, 2025. URL https://github.
com/Luffy03/VoCo. [Code].

[5] Rachit Saluja and Verena Chung. BraTS 2023 Lesion-Wise Performance Metrics for
Segmentation Challenges. GitHub, 2023. URL https://github.com/rachitsaluja/
BraTS-2023-Metrics. [Code].
