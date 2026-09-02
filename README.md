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

- **AMAES** — masked reconstruction pretraining
- **FOMO2JOMO** — cross-contrast reconstruction
- **VoCo** — spatial/contextual representation learning
- **Neuro-JEPA** — latent-predictive representation learning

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
