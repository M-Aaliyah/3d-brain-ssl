"""
Plot label efficiency results for brain and cardiac segmentation.
"""

from pathlib import Path
import matplotlib.pyplot as plt

BRATS_OUT_DIR = Path("label_efficiency_plots/brats")
CARE_OUT_DIR = Path("label_efficiency_plots/care")
BRATS_OUT_DIR.mkdir(parents=True, exist_ok=True)
CARE_OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_SIZE = 12.0
FIG_WIDTH = 4.9
FIG_HEIGHT = 3.15

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": FONT_SIZE,
        "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "savefig.dpi": 300,
    }
)

# Brain results

brats_label_counts = [8, 83, 330, 660]

data = {
    "voxel_dice": {
        "nnU-Net": {8: 0.681, 83: 0.840, 330: 0.900, 660: 0.890},
        "UNet-B — from scratch": {8: 0.646, 83: 0.804, 330: 0.863, 660: 0.888},
        "UNet-B — AMAES": {8: 0.672, 83: 0.823, 330: 0.800, 660: 0.861},
        "UNet-B — VoCo": {8: 0.669, 83: 0.819, 330: 0.872, 660: 0.880},
        "MultiModalUNetVAE — from scratch": {
            8: 0.427,
            83: 0.798,
            330: 0.849,
            660: 0.850,
        },
        "MultiModalUNetVAE — FOMO2JOMO": {8: 0.472, 83: 0.821, 330: 0.865, 660: 0.865},
        "ViT-Tiny — from scratch": {8: 0.531, 83: 0.646, 330: 0.699, 660: 0.676},
        "ViT-Tiny — VoCo": {8: 0.553, 83: 0.704, 330: 0.734, 660: 0.743},
        "ViT-Tiny — Neuro-JEPA": {8: 0.327, 83: 0.556, 330: 0.612, 660: 0.630},
    },
    "lesion_dice": {
        "nnU-Net": {8: 0.602, 83: 0.725, 330: 0.780, 660: 0.771},
        "UNet-B — from scratch": {8: 0.609, 83: 0.765, 330: 0.816, 660: 0.840},
        "UNet-B — AMAES": {8: 0.626, 83: 0.787, 330: 0.720, 660: 0.811},
        "UNet-B — VoCo": {8: 0.631, 83: 0.778, 330: 0.822, 660: 0.820},
        "MultiModalUNetVAE — from scratch": {
            8: 0.388,
            83: 0.747,
            330: 0.789,
            660: 0.780,
        },
        "MultiModalUNetVAE — FOMO2JOMO": {8: 0.441, 83: 0.701, 330: 0.787, 660: 0.775},
        "ViT-Tiny — from scratch": {8: 0.496, 83: 0.612, 330: 0.663, 660: 0.641},
        "ViT-Tiny — VoCo": {8: 0.514, 83: 0.662, 330: 0.686, 660: 0.706},
        "ViT-Tiny — Neuro-JEPA": {8: 0.305, 83: 0.525, 330: 0.575, 660: 0.597},
    },
    "voxel_hd95": {
        "nnU-Net": {8: 68.403, 83: 34.479, 330: 13.859, 660: 15.451},
        "UNet-B — from scratch": {8: 48.271, 83: 19.440, 330: 12.157, 660: 11.936},
        "UNet-B — AMAES": {8: 40.583, 83: 18.083, 330: 21.673, 660: 13.592},
        "UNet-B — VoCo": {8: 33.784, 83: 16.661, 330: 12.411, 660: 15.106},
        "MultiModalUNetVAE — from scratch": {
            8: 41.742,
            83: 19.948,
            330: 15.440,
            660: 15.122,
        },
        "MultiModalUNetVAE — FOMO2JOMO": {
            8: 32.532,
            83: 23.684,
            330: 15.882,
            660: 15.639,
        },
        "ViT-Tiny — from scratch": {8: 54.803, 83: 52.706, 330: 46.530, 660: 59.360},
        "ViT-Tiny — VoCo": {8: 34.304, 83: 26.418, 330: 27.624, 660: 21.315},
        "ViT-Tiny — Neuro-JEPA": {8: 104.602, 83: 45.830, 330: 32.487, 660: 33.963},
    },
    "lesion_hd95": {
        "nnU-Net": {8: 105.122, 83: 79.120, 330: 58.334, 660: 63.308},
        "UNet-B — from scratch": {8: 87.812, 83: 47.497, 330: 38.794, 660: 31.424},
        "UNet-B — AMAES": {8: 82.025, 83: 48.093, 330: 67.893, 660: 41.715},
        "UNet-B — VoCo": {8: 74.788, 83: 46.180, 330: 38.489, 660: 42.358},
        "MultiModalUNetVAE — from scratch": {
            8: 149.372,
            83: 57.151,
            330: 48.811,
            660: 52.188,
        },
        "MultiModalUNetVAE — FOMO2JOMO": {
            8: 106.480,
            83: 82.101,
            330: 52.153,
            660: 54.650,
        },
        "ViT-Tiny — from scratch": {8: 122.109, 83: 84.937, 330: 73.290, 660: 84.130},
        "ViT-Tiny — VoCo": {8: 111.955, 83: 71.341, 330: 68.356, 660: 62.978},
        "ViT-Tiny — Neuro-JEPA": {8: 154.845, 83: 120.357, 330: 102.302, 660: 92.528},
    },
}

styles = {
    "nnU-Net": dict(color="#222222", marker="o", linestyle="-", linewidth=2.0),
    "UNet-B — from scratch": dict(color="#145DA0", marker="o", linestyle="--"),
    "UNet-B — AMAES": dict(color="#2E86C1", marker="^", linestyle="-"),
    "UNet-B — VoCo": dict(color="#73B3D8", marker="s", linestyle="-"),
    "MultiModalUNetVAE — from scratch": dict(
        color="#B44A00", marker="o", linestyle="--"
    ),
    "MultiModalUNetVAE — FOMO2JOMO": dict(color="#F28E3B", marker="D", linestyle="-"),
    "ViT-Tiny — from scratch": dict(color="#087A36", marker="o", linestyle="--"),
    "ViT-Tiny — VoCo": dict(color="#2FA456", marker="s", linestyle="-"),
    "ViT-Tiny — Neuro-JEPA": dict(color="#72BE78", marker="^", linestyle="-"),
}

plot_order = [
    "nnU-Net",
    "UNet-B — from scratch",
    "UNet-B — AMAES",
    "UNet-B — VoCo",
    "MultiModalUNetVAE — from scratch",
    "MultiModalUNetVAE — FOMO2JOMO",
    "ViT-Tiny — from scratch",
    "ViT-Tiny — VoCo",
    "ViT-Tiny — Neuro-JEPA",
]

legend_labels = {
    "nnU-Net": "nnU-Net",
    "UNet-B — from scratch": "UNet: scratch",
    "UNet-B — AMAES": "UNet: AMAES",
    "UNet-B — VoCo": "UNet: VoCo",
    "MultiModalUNetVAE — from scratch": "MMUNet: scratch",
    "MultiModalUNetVAE — FOMO2JOMO": "MMUNet: FOMO2JOMO",
    "ViT-Tiny — from scratch": "ViT: scratch",
    "ViT-Tiny — VoCo": "ViT: VoCo",
    "ViT-Tiny — Neuro-JEPA": "ViT: Neuro-JEPA",
}

# Cardiac results
care_label_counts = [1, 6, 21, 42]

care_data = {
    "dice": {
        "nnU-Net": {1: 0.544, 6: 0.924, 21: 0.940, 42: 0.942},
        "UNet-B — from scratch": {1: 0.516, 6: 0.924, 21: 0.943, 42: 0.943},
        "UNet-B — AMAES": {1: 0.523, 6: 0.913, 21: 0.938, 42: 0.943},
        "UNet-B — VoCo": {1: 0.476, 6: 0.917, 21: 0.944, 42: 0.943},
    },
    "hd95": {
        "nnU-Net": {1: 88.826, 6: 11.263, 21: 9.136, 42: 6.968},
        "UNet-B — from scratch": {1: 93.688, 6: 13.384, 21: 5.992, 42: 3.685},
        "UNet-B — AMAES": {1: 97.705, 6: 26.095, 21: 15.681, 42: 3.956},
        "UNet-B — VoCo": {1: 93.927, 6: 16.814, 21: 10.568, 42: 4.462},
    },
}

care_models = [
    "nnU-Net",
    "UNet-B — from scratch",
    "UNet-B — AMAES",
    "UNet-B — VoCo",
]


def plot_metric(
    metric_key,
    y_label,
    filename,
    data_dict=data,
    counts=brats_label_counts,
    models=plot_order,
    style_dict=styles,
    label_dict=legend_labels,
    out_dir=BRATS_OUT_DIR,
    legend_loc=None,
    dataset_split_mode="patients",
):
    x_vals = list(range(len(counts)))
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

    for model in models:
        y = [data_dict[metric_key][model][n] for n in counts]

        ax.plot(
            x_vals,
            y,
            label=label_dict[model],
            **style_dict[model],
            markeredgewidth=0.5,
        )

    ax.set_xlabel(f"Labelled finetuning {dataset_split_mode}", labelpad=2)
    ax.set_ylabel(y_label, labelpad=2)

    ax.set_xticks(x_vals)
    ax.set_xticklabels([str(n) for n in counts])

    ax.grid(
        True,
        which="major",
        axis="both",
        linewidth=0.5,
        alpha=0.22,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(-0.08, len(counts) - 0.48)

    vals = [data_dict[metric_key][model][n] for model in models for n in counts]

    ymin, ymax = min(vals), max(vals)
    span = ymax - ymin

    if "dice" in metric_key:
        ax.set_ylim(
            max(0, ymin - 0.12 * span),
            min(1.0, ymax + 0.04 * span),
        )
    else:
        ax.set_ylim(
            max(0, ymin - 0.03 * span),
            ymax + 0.16 * span,
        )

    if legend_loc is None:
        legend_loc = "lower right" if "dice" in metric_key else "upper right"

    legend = ax.legend(
        loc=legend_loc,
        ncol=2 if len(models) > 4 else 1,
        frameon=True,
        fancybox=False,
        framealpha=0.88,
        borderpad=0.22,
        columnspacing=0.50,
        handlelength=1.35,
        handletextpad=0.25,
        labelspacing=0.10,
        borderaxespad=0.25,
    )

    legend.get_frame().set_linewidth(0.5)
    legend.get_frame().set_edgecolor("0.72")
    legend.get_frame().set_facecolor("white")

    fig.tight_layout(pad=0.30)

    fig.savefig(
        out_dir / f"{filename}.png",
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.02,
    )

    plt.close(fig)


# Brain plots
plot_metric(
    "voxel_dice",
    "Mean Dice",
    "voxel_mean_dice",
    dataset_split_mode="patients",
)
plot_metric(
    "voxel_hd95",
    "Mean HD95 (mm)",
    "voxel_mean_hd95",
    dataset_split_mode="patients",
)
plot_metric(
    "lesion_dice",
    "Mean lesion-wise Dice",
    "lesion_mean_dice",
    dataset_split_mode="patients",
)
plot_metric(
    "lesion_hd95",
    "Mean lesion-wise HD95 (mm)",
    "lesion_mean_hd95",
    dataset_split_mode="patients",
)

# Cardiac plots
plot_metric(
    "dice",
    "Mean Dice",
    "care_mean_dice",
    data_dict=care_data,
    counts=care_label_counts,
    models=care_models,
    out_dir=CARE_OUT_DIR,
    dataset_split_mode="cases",
)
plot_metric(
    "hd95",
    "Mean HD95 (mm)",
    "care_mean_hd95",
    data_dict=care_data,
    counts=care_label_counts,
    models=care_models,
    out_dir=CARE_OUT_DIR,
    dataset_split_mode="cases",
)

print(f"Saved brain plots to: {BRATS_OUT_DIR.resolve()}")
print(f"Saved cardiac plots to: {CARE_OUT_DIR.resolve()}")
