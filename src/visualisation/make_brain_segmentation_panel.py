"""Create a panel of brain segmentation visualisations."""

from pathlib import Path
from itertools import product, permutations

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl")

IMAGE_DIR = ROOT / "data/nnunet/nnUNet_raw/Dataset001_BraTSMEN/imagesTs"
GT_DIR = ROOT / "data/nnunet/nnUNet_raw/Dataset001_BraTSMEN/labelsTs"

MODEL_INFO = {
    "AMAES\nUNet-B": {
        "pred": ROOT / "artifacts/predictions/unet_b/amaes/encoder_only",
        "gt": ROOT / "artifacts/predictions/unet_b/amaes/encoder_only_gt",
    },
    "VoCo\nUNet-B": {
        "pred": ROOT / "artifacts/predictions/unet_b/voco_unetb",
        "gt": ROOT / "artifacts/predictions/unet_b/voco_unetb_gt",
    },
    "FOMO2JOMO\nMultiModalUNetVAE": {
        "pred": ROOT
        / "artifacts/predictions/mmunetvae/fomo2jomo/encoder_only_unfrozen_v1",
        "gt": ROOT
        / "artifacts/predictions/mmunetvae/fomo2jomo/encoder_only_unfrozen_v1_gt",
    },
    "VoCo\nViT-Tiny": {
        "pred": ROOT / "artifacts/predictions/vit_tiny/voco_vit",
        "gt": ROOT / "artifacts/predictions/vit_tiny/voco_vit_gt",
    },
    "Neuro-JEPA\nViT-Tiny": {
        "pred": ROOT / "artifacts/predictions/vit_tiny/jepa_vit",
        "gt": ROOT / "artifacts/predictions/vit_tiny/jepa_vit_gt",
    },
    "nnU-Net": {
        "pred": ROOT / "data/nnunet/nnunet_predictions_150ep_bestckpt_full",
        "gt": None,
    },
}

OUT_DIR = ROOT / "artifacts/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FORCE_CASE = None

REGIONS = {
    "WT": lambda x: x > 0,
    "TC": lambda x: np.isin(x, [1, 3]),
    "ET": lambda x: x == 3,
}

GT_COLOR = "#F2D94E"
GT_CMAP = ListedColormap([GT_COLOR])
PRED_COLOR = "#E41A1C"


def load_nii(path):
    return np.rint(nib.load(str(path)).get_fdata()).astype(np.uint8)


def load_image(path):
    return nib.load(str(path)).get_fdata().astype(np.float32)


def dice(a, b):
    a = a.astype(bool)
    b = b.astype(bool)

    denominator = a.sum() + b.sum()

    if denominator == 0:
        return 1.0

    return 2.0 * np.logical_and(a, b).sum() / denominator


def macro_dice(pred, gt):
    return float(
        np.mean(
            [
                dice(REGIONS["ET"](pred), REGIONS["ET"](gt)),
                dice(REGIONS["TC"](pred), REGIONS["TC"](gt)),
                dice(REGIONS["WT"](pred), REGIONS["WT"](gt)),
            ]
        )
    )


def class_dice(pred, gt):
    scores = []

    for label in (1, 2, 3):
        scores.append(dice(pred == label, gt == label))

    return float(np.mean(scores))


def available_cases(directory):
    return {path.name.removesuffix(".nii.gz") for path in directory.glob("*.nii.gz")}


def apply_spatial_transform(
    array,
    swap_xy=False,
    flip_x=False,
    flip_y=False,
    flip_z=False,
):
    out = array

    if swap_xy:
        out = np.swapaxes(out, 0, 1)

    if flip_x:
        out = np.flip(out, axis=0)

    if flip_y:
        out = np.flip(out, axis=1)

    if flip_z:
        out = np.flip(out, axis=2)

    return out


def apply_label_map(array, mapping):
    out = np.zeros_like(array, dtype=np.uint8)

    for source, target in mapping.items():
        out[array == source] = target

    return out


def find_spatial_transform(source_gt, target_gt):
    target_fg = target_gt > 0

    best_score = -1
    best_params = None

    for swap_xy, flip_x, flip_y, flip_z in product(
        [False, True],
        repeat=4,
    ):
        transformed = apply_spatial_transform(
            source_gt,
            swap_xy=swap_xy,
            flip_x=flip_x,
            flip_y=flip_y,
            flip_z=flip_z,
        )

        if transformed.shape != target_gt.shape:
            continue

        score = dice(
            transformed[::2, ::2, ::2] > 0,
            target_fg[::2, ::2, ::2],
        )

        if score > best_score:
            best_score = score
            best_params = {
                "swap_xy": swap_xy,
                "flip_x": flip_x,
                "flip_y": flip_y,
                "flip_z": flip_z,
            }

    transformed = apply_spatial_transform(
        source_gt,
        **best_params,
    )

    full_score = dice(
        transformed > 0,
        target_gt > 0,
    )

    return best_params, full_score


def find_label_map(source_gt, target_gt):
    best_score = -1
    best_mapping = None

    for perm in permutations((1, 2, 3)):
        mapping = {
            1: perm[0],
            2: perm[1],
            3: perm[2],
        }

        remapped = apply_label_map(
            source_gt,
            mapping,
        )

        score = class_dice(
            remapped,
            target_gt,
        )

        if score > best_score:
            best_score = score
            best_mapping = mapping

    return best_mapping, best_score


def align_prediction(array, alignment):
    out = apply_spatial_transform(
        array,
        **alignment["spatial"],
    )

    out = apply_label_map(
        out,
        alignment["labels"],
    )

    return out


def square_bounds(mask, padding=18, min_size=100):
    height, width = mask.shape
    coords = np.argwhere(mask)

    if len(coords) == 0:
        size = min(height, width)
        y0 = (height - size) // 2
        x0 = (width - size) // 2

        return y0, y0 + size, x0, x0 + size

    low = coords.min(axis=0)
    high = coords.max(axis=0)

    cy = int((low[0] + high[0]) / 2)
    cx = int((low[1] + high[1]) / 2)

    size = max(
        int(high[0] - low[0] + 1),
        int(high[1] - low[1] + 1),
    )

    size = max(
        size + 2 * padding,
        min_size,
    )

    size = min(
        size,
        height,
        width,
    )

    y0 = cy - size // 2
    x0 = cx - size // 2

    y0 = max(
        0,
        min(y0, height - size),
    )

    x0 = max(
        0,
        min(x0, width - size),
    )

    return y0, y0 + size, x0, x0 + size


def crop(array, bounds):
    y0, y1, x0, x1 = bounds
    return array[y0:y1, x0:x1]


shared = available_cases(GT_DIR)

for info in MODEL_INFO.values():
    shared &= available_cases(info["pred"])

    if info["gt"] is not None:
        shared &= available_cases(info["gt"])

image_cases = {
    path.name.replace("_0001.nii.gz", "") for path in IMAGE_DIR.glob("*_0001.nii.gz")
}

shared &= image_cases
shared = sorted(shared)

print(f"Shared test cases: {len(shared)}")

if not shared:
    raise RuntimeError("No test cases are shared across every method.")


alignment_candidates = []

for candidate in shared:
    gt = load_nii(GT_DIR / f"{candidate}.nii.gz")

    labels = set(np.unique(gt))

    if {1, 2, 3}.issubset(labels):
        alignment_candidates.append(
            (
                int((gt > 0).sum()),
                candidate,
            )
        )

if not alignment_candidates:
    raise RuntimeError("Could not find a shared case containing labels 1, 2 and 3.")

alignment_candidates.sort(reverse=True)
alignment_case = alignment_candidates[0][1]

print(f"Alignment reference case: {alignment_case}")

canonical_alignment_gt = load_nii(GT_DIR / f"{alignment_case}.nii.gz")

alignments = {}


for model_name, info in MODEL_INFO.items():
    if info["gt"] is None:
        alignments[model_name] = {
            "spatial": {
                "swap_xy": False,
                "flip_x": False,
                "flip_y": False,
                "flip_z": False,
            },
            "labels": {
                1: 1,
                2: 2,
                3: 3,
            },
        }

        continue

    source_gt = load_nii(info["gt"] / f"{alignment_case}.nii.gz")

    spatial, spatial_score = find_spatial_transform(
        source_gt,
        canonical_alignment_gt,
    )

    spatial_gt = apply_spatial_transform(
        source_gt,
        **spatial,
    )

    labels, label_score = find_label_map(
        spatial_gt,
        canonical_alignment_gt,
    )

    corrected_gt = apply_label_map(
        spatial_gt,
        labels,
    )

    final_score = class_dice(
        corrected_gt,
        canonical_alignment_gt,
    )

    alignments[model_name] = {
        "spatial": spatial,
        "labels": labels,
    }

    print()
    print(model_name.replace("\n", " "))
    print(f"  spatial: {spatial}")
    print(f"  foreground Dice: {spatial_score:.4f}")
    print(f"  label mapping: {labels}")
    print(f"  class Dice after correction: {final_score:.4f}")


print("\nAlignment validation")

validation_cases = shared[:5]

for candidate in validation_cases:
    canonical_gt = load_nii(GT_DIR / f"{candidate}.nii.gz")

    print(f"\n{candidate}")

    for model_name, info in MODEL_INFO.items():
        if info["gt"] is None:
            continue

        source_gt = load_nii(info["gt"] / f"{candidate}.nii.gz")

        corrected_gt = align_prediction(
            source_gt,
            alignments[model_name],
        )

        print(
            f"  {model_name.replace(chr(10), ' '):30s} "
            f"{macro_dice(corrected_gt, canonical_gt):.4f}"
        )


if FORCE_CASE is not None:
    if FORCE_CASE not in shared:
        raise ValueError(f"{FORCE_CASE} is not shared across every method.")

    case = FORCE_CASE

else:
    case_scores = {}

    for i, candidate in enumerate(shared):
        gt = load_nii(GT_DIR / f"{candidate}.nii.gz")

        scores = []

        for model_name, info in MODEL_INFO.items():
            pred = load_nii(info["pred"] / f"{candidate}.nii.gz")

            pred = align_prediction(
                pred,
                alignments[model_name],
            )

            scores.append(macro_dice(pred, gt))

        case_scores[candidate] = float(np.mean(scores))

        if (i + 1) % 25 == 0:
            print(f"Processed {i + 1}/{len(shared)} cases")

    median_score = np.median(list(case_scores.values()))

    case = min(
        case_scores,
        key=lambda candidate: abs(case_scores[candidate] - median_score),
    )

    print()
    print(f"Median cross-model Dice: " f"{median_score:.4f}")
    print(f"Selected case: {case}")
    print(f"Selected score: " f"{case_scores[case]:.4f}")


image = load_image(IMAGE_DIR / f"{case}_0001.nii.gz")

gt = load_nii(GT_DIR / f"{case}.nii.gz")

predictions = {}

for model_name, info in MODEL_INFO.items():
    pred = load_nii(info["pred"] / f"{case}.nii.gz")

    predictions[model_name] = align_prediction(
        pred,
        alignments[model_name],
    )


print("\nSelected-case Dice")

for model_name, pred in predictions.items():
    print(f"{model_name.replace(chr(10), ' '):30s} " f"{macro_dice(pred, gt):.4f}")


wt_areas = REGIONS["WT"](gt).sum(axis=(0, 1))
tc_areas = REGIONS["TC"](gt).sum(axis=(0, 1))
et_areas = REGIONS["ET"](gt).sum(axis=(0, 1))


def normalise(values):
    maximum = values.max()

    if maximum == 0:
        return np.zeros_like(
            values,
            dtype=float,
        )

    return values / maximum


slice_score = normalise(wt_areas) + normalise(tc_areas) + normalise(et_areas)

z = int(np.argmax(slice_score))

print(f"Selected axial slice: {z}")


def view(volume):
    return np.rot90(volume[:, :, z])


image_slice = view(image)

brain_values = image_slice[image_slice != 0]

if brain_values.size:
    vmin, vmax = np.percentile(
        brain_values,
        [1, 99],
    )
else:
    vmin, vmax = np.percentile(
        image_slice,
        [1, 99],
    )


def show_mri(ax, image_data):
    ax.imshow(
        image_data,
        cmap="gray",
        vmin=vmin,
        vmax=vmax,
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)


def add_gt(ax, mask):
    overlay = np.ma.masked_where(
        ~mask,
        mask.astype(float),
    )

    ax.imshow(
        overlay,
        cmap=GT_CMAP,
        alpha=0.55,
        vmin=0,
        vmax=1,
    )


def add_prediction(ax, mask):
    if mask.any():
        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors=[PRED_COLOR],
            linewidths=1.8,
        )


n_rows = len(REGIONS)
n_cols = 1 + len(MODEL_INFO)

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(10.7, 5.8),
)

column_titles = [
    "Input MRI",
    *MODEL_INFO.keys(),
]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(
        title,
        fontsize=10.5,
        fontweight="bold",
        pad=7,
    )


for row, (region_name, region_fn) in enumerate(REGIONS.items()):
    gt_mask = view(region_fn(gt))

    prediction_masks = {
        model_name: view(region_fn(pred)) for model_name, pred in predictions.items()
    }

    combined_mask = gt_mask.copy()

    for pred_mask in prediction_masks.values():
        combined_mask |= pred_mask

    close_bounds = square_bounds(
        combined_mask,
        padding=15,
        min_size=90,
    )

    show_mri(
        axes[row, 0],
        image_slice,
    )

    for col, model_name in enumerate(
        MODEL_INFO,
        start=1,
    ):
        close_image = crop(
            image_slice,
            close_bounds,
        )

        close_gt = crop(
            gt_mask,
            close_bounds,
        )

        close_pred = crop(
            prediction_masks[model_name],
            close_bounds,
        )

        show_mri(
            axes[row, col],
            close_image,
        )

        add_gt(
            axes[row, col],
            close_gt,
        )

        add_prediction(
            axes[row, col],
            close_pred,
        )

    axes[row, 0].set_ylabel(
        region_name,
        fontsize=11,
        fontweight="bold",
        rotation=90,
        labelpad=8,
    )


legend_handles = [
    Patch(
        facecolor=GT_COLOR,
        edgecolor="black",
        alpha=0.55,
        label="Ground truth",
    ),
    Line2D(
        [0],
        [0],
        color=PRED_COLOR,
        linewidth=2,
        label="Prediction",
    ),
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=7,
    frameon=True,
    fontsize=8.3,
    bbox_to_anchor=(0.5, 0.015),
    borderpad=0.35,
    handlelength=2.0,
    columnspacing=1.2,
)

fig.suptitle(
    f"BraTS2023-MEN full-data qualitative comparison ({case})",
    fontsize=12.5,
    fontweight="bold",
    y=0.99,
)

plt.subplots_adjust(
    left=0.035,
    right=0.995,
    top=0.88,
    bottom=0.11,
    wspace=0.01,
    hspace=0.055,
)

png_path = OUT_DIR / "qualitative_brain_full.png"
pdf_path = OUT_DIR / "qualitative_brain_full.pdf"

fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.04,
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
    pad_inches=0.04,
)

plt.close(fig)

print()
print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")
