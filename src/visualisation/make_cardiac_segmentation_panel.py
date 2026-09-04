"""Create a panel of cardiac segmentation visualisations."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/vol/biomedic2/bglocker_studproj/am525/3d-brain-ssl")

DATA_DIR = Path("/vol/biomedic2/bglocker_studproj/am525/data/care-preprocessed/CARE")

MODEL_DIRS = {
    "AMAES\nUNet-B": (
        ROOT / "artifacts/predictions/unet_b/amaes/encoder_only_unfrozen_care"
    ),
    "VoCo\nUNet-B": (
        ROOT / "artifacts/predictions/unet_b/voco/encoder_only_unfrozen_care"
    ),
    "nnU-Net": (ROOT / "artifacts/predictions/nnunet/care/full_bestckpt_npy"),
}

OUT_DIR = ROOT / "artifacts/figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FORCE_CASE = None

STRUCTURES = {
    "MYO": 1,
    "LA": 2,
    "LV": 3,
    "RA": 4,
    "RV": 5,
    "AO": 6,
    "PA": 7,
}

GT_COLOR = "#F2D94E"
PRED_COLOR = "#E41A1C"

GT_CMAP = ListedColormap([GT_COLOR])


def find_case_file(case):
    matches = list(DATA_DIR.rglob(f"{case}.npy"))

    if not matches:
        raise FileNotFoundError(f"Could not find {case}.npy under {DATA_DIR}")

    if len(matches) > 1:
        print(f"Multiple data files found for {case}:")
        for path in matches:
            print(f"  {path}")
        print(f"Using: {matches[0]}")

    return matches[0]


def load_case(case):
    arr = np.load(find_case_file(case))

    if arr.ndim != 4 or arr.shape[0] < 2:
        raise ValueError(f"Expected CARE array with shape (2,D,H,W), got {arr.shape}")

    image = arr[0].astype(np.float32)
    gt = arr[1].astype(np.uint8)

    return image, gt


def load_prediction(directory, case):
    path = directory / f"{case}.npy"

    if not path.exists():
        raise FileNotFoundError(path)

    pred = np.load(path)

    if pred.ndim == 4 and pred.shape[0] == 1:
        pred = pred[0]

    return np.asarray(pred).astype(np.uint8)


def dice(a, b):
    a = a.astype(bool)
    b = b.astype(bool)

    denominator = a.sum() + b.sum()

    if denominator == 0:
        return 1.0

    intersection = np.logical_and(a, b).sum()

    return 2.0 * intersection / denominator


def macro_dice(pred, gt):
    return float(
        np.mean([dice(pred == label, gt == label) for label in STRUCTURES.values()])
    )


def cases_in(directory):
    return {path.stem for path in directory.glob("Case*.npy")}


def square_bounds(mask, padding=15, min_size=96):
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

    size = max(size + 2 * padding, min_size)
    size = min(size, height, width)

    y0 = cy - size // 2
    x0 = cx - size // 2

    y0 = max(0, min(y0, height - size))
    x0 = max(0, min(x0, width - size))

    return y0, y0 + size, x0, x0 + size


def crop(array, bounds):
    y0, y1, x0, x1 = bounds
    return array[y0:y1, x0:x1]


def get_slice(volume, z):
    return np.rot90(volume[z])


shared = None

for directory in MODEL_DIRS.values():
    current_cases = cases_in(directory)

    if shared is None:
        shared = current_cases
    else:
        shared &= current_cases

shared = sorted(shared)

print(f"Shared CARE test cases: {len(shared)}")
print(shared)

if not shared:
    raise RuntimeError("No CARE cases are shared across all displayed models.")


if FORCE_CASE is not None:
    if FORCE_CASE not in shared:
        raise ValueError(f"{FORCE_CASE} is not available for every model.")

    case = FORCE_CASE

else:
    case_scores = {}

    for candidate in shared:
        _, gt = load_case(candidate)

        scores = []

        for model_name, directory in MODEL_DIRS.items():
            pred = load_prediction(directory, candidate)

            if pred.shape != gt.shape:
                raise ValueError(
                    f"{candidate}: {model_name} prediction has "
                    f"shape {pred.shape}, GT has shape {gt.shape}"
                )

            scores.append(macro_dice(pred, gt))

        case_scores[candidate] = float(np.mean(scores))

    median_score = np.median(list(case_scores.values()))

    case = min(
        case_scores,
        key=lambda candidate: abs(case_scores[candidate] - median_score),
    )

    print(f"Median cross-model Dice: {median_score:.4f}")
    print(f"Selected case: {case}")
    print(f"Selected case score: {case_scores[case]:.4f}")


image, gt = load_case(case)

predictions = {
    name: load_prediction(directory, case) for name, directory in MODEL_DIRS.items()
}

print()
print(f"Selected case: {case}")
print(f"Image shape: {image.shape}")
print(f"GT shape: {gt.shape}")
print(f"GT labels: {np.unique(gt)}")

for name, pred in predictions.items():
    print(
        f"{name.replace(chr(10), ' ')}: "
        f"shape={pred.shape}, "
        f"labels={np.unique(pred)}, "
        f"macro Dice={macro_dice(pred, gt):.4f}"
    )

    if pred.shape != gt.shape:
        raise ValueError(
            f"{name} prediction shape {pred.shape} " f"does not match GT {gt.shape}"
        )


finite_values = image[np.isfinite(image)]

if finite_values.size:
    vmin, vmax = np.percentile(
        finite_values,
        [1, 99],
    )
else:
    vmin, vmax = 0.0, 1.0


def show_image(ax, image_slice):
    ax.imshow(
        image_slice,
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


n_rows = len(STRUCTURES)
n_cols = 1 + len(MODEL_DIRS)

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(5.7, 11.3),
)

column_titles = [
    "Input CT",
    *MODEL_DIRS.keys(),
]

for col, title in enumerate(column_titles):
    axes[0, col].set_title(
        title,
        fontsize=11,
        fontweight="bold",
        pad=7,
    )


for row, (structure_name, label) in enumerate(STRUCTURES.items()):
    structure_3d = gt == label

    areas = structure_3d.sum(axis=(1, 2))

    if areas.max() == 0:
        print(f"Warning: no GT voxels found for {structure_name}")
        z = image.shape[0] // 2
    else:
        z = int(np.argmax(areas))

    print(f"{structure_name}: axial slice {z}, " f"GT pixels={int(areas[z])}")

    image_slice = get_slice(image, z)
    gt_mask = get_slice(structure_3d, z)
    whole_heart_mask = get_slice(gt > 0, z)

    input_bounds = square_bounds(
        whole_heart_mask,
        padding=25,
        min_size=170,
    )

    close_bounds = square_bounds(
        gt_mask,
        padding=18,
        min_size=90,
    )

    input_image = crop(
        image_slice,
        input_bounds,
    )

    show_image(
        axes[row, 0],
        input_image,
    )

    for col, model_name in enumerate(
        MODEL_DIRS,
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

        pred_mask = get_slice(
            predictions[model_name] == label,
            z,
        )

        pred_mask = crop(
            pred_mask,
            close_bounds,
        )

        show_image(
            axes[row, col],
            close_image,
        )

        add_gt(
            axes[row, col],
            close_gt,
        )

        add_prediction(
            axes[row, col],
            pred_mask,
        )

    axes[row, 0].set_ylabel(
        structure_name,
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
    ncol=2,
    frameon=True,
    fontsize=11,
    bbox_to_anchor=(0.5, 0.018),
    borderpad=0.4,
    handlelength=2.2,
    columnspacing=1.6,
)

fig.suptitle(
    f"CARE-Whole Heart full-data qualitative comparison ({case})",
    fontsize=12,
    fontweight="bold",
    y=1.01,
)

plt.subplots_adjust(
    left=0.065,
    right=0.995,
    top=0.91,
    bottom=0.075,
    wspace=0.01,
    hspace=0.055,
)

png_path = OUT_DIR / "qualitative_care_full.png"
pdf_path = OUT_DIR / "qualitative_care_full.pdf"

fig.savefig(
    png_path,
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.05,
)

fig.savefig(
    pdf_path,
    bbox_inches="tight",
    pad_inches=0.05,
)

plt.close(fig)

print()
print(f"Saved: {png_path}")
print(f"Saved: {pdf_path}")
