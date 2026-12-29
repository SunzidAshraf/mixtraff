"""Charts that compare the detectors, saved as PNG files."""

from pathlib import Path

import pandas as pd

from . import CLASSES
from .evaluate import table

# Fixed order and names, so a detector looks the same in every chart
DETECTORS = {
    "scratch": "From scratch",
    "coco": "COCO",
    "dinov3": "DINOv3",
    "coco_dinov3": "COCO + DINOv3",
    "dhaka_ai_only": "COCO, Dhaka-AI only",
    "improved": "Improved",
    "night": "Improved for night",
}
DATASETS = {"dhaka_ai": "Dhaka-AI", "bnvd": "BNVD"}
BLUE, INK, SOFT, GRID, PALE = "#257de0", "#191919", "#666666", "#e4e4e4", "#c4c4c4"
STEPS = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SCORE = "mAP50-95"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {"text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 10}
    style |= {"axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11}
    plt.rcParams.update(style | {"axes.titlelocation": "left", "savefig.dpi": 160, "savefig.bbox": "tight"})
    return plt


def _known(names) -> list[str]:
    found = set(names)
    return [name for name in DETECTORS if name in found]


def compare(results: Path, split: str, out: Path) -> Path:
    """One bar per detector, with a panel for each dataset."""
    plt = _pyplot()
    scores = table(results, split)
    names = _known(scores["detector"])
    figure, axes = plt.subplots(1, 2, figsize=(9, 0.5 * len(names) + 1.2), sharey=True, sharex=True)
    for axis, (dataset, title) in zip(axes, DATASETS.items(), strict=True):
        values = scores[scores["part"] == f"{split}_{dataset}"].set_index("detector")["map"].reindex(names)
        axis.barh([DETECTORS[n] for n in names], values, height=0.5, color=BLUE)
        for i, value in enumerate(values):
            axis.text(value + 0.01, i, f"{value:.3f}", va="center")
        axis.set(title=title, xlim=(0, min(1, scores["map"].max() * 1.2)), xticks=[])
        axis.spines["bottom"].set_visible(False)
        axis.tick_params(length=0)
    axes[0].invert_yaxis()
    figure.suptitle(f"{SCORE} on the {'test' if split == 'test' else 'validation'} photos", x=0.02, ha="left", y=1.04)
    figure.savefig(out)
    plt.close(figure)
    return out


def by_class(results: Path, split: str, out: Path) -> Path:
    """Average precision for every detector and vehicle type on Dhaka-AI."""
    from matplotlib.colors import LinearSegmentedColormap

    plt = _pyplot()
    scores = table(results, split).query(f"part == '{split}_dhaka_ai'").set_index("detector")
    names = _known(scores.index)
    kinds = [k for k in CLASSES if f"ap_{k}" in scores]
    values = scores.loc[names, [f"ap_{k}" for k in kinds]].to_numpy(dtype=float)
    figure, axis = plt.subplots(figsize=(0.85 * len(kinds) + 1.5, 0.5 * len(names) + 1))
    axis.pcolormesh(
        values, cmap=LinearSegmentedColormap.from_list("blue", STEPS), vmin=0, vmax=1, edgecolors="white", linewidth=2
    )
    for row, line in enumerate(values):
        for column, value in enumerate(line):
            text = "–" if pd.isna(value) else f"{value:.2f}"
            axis.text(column + 0.5, row + 0.5, text, ha="center", va="center", color="white" if value > 0.45 else INK)
    axis.set_xticks([i + 0.5 for i in range(len(kinds))], kinds)
    axis.set_yticks([i + 0.5 for i in range(len(names))], [DETECTORS[n] for n in names])
    axis.invert_yaxis()
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    axis.set_title(f"{SCORE} by vehicle type, Dhaka-AI")
    figure.savefig(out)
    plt.close(figure)
    return out


def learning(runs: Path, out: Path) -> Path:
    """Validation score after every epoch. Each panel shows one detector, with the others in gray."""
    plt = _pyplot()
    curves = {}
    for name in _known(p.parent.name for p in Path(runs).glob("*/results.csv")):
        log = pd.read_csv(Path(runs) / name / "results.csv")
        log.columns = log.columns.str.strip()
        curves[name] = log["epoch"], log["metrics/mAP50-95(B)"]
    figure, axes = plt.subplots(
        1, len(curves), figsize=(2.6 * len(curves) + 0.6, 2.6), sharex=True, sharey=True, squeeze=False
    )
    for axis, name in zip(axes[0], curves, strict=True):
        for other in curves:
            axis.plot(*curves[other], color=PALE, linewidth=1)
        axis.plot(*curves[name], color=BLUE, linewidth=2)
        axis.set(title=DETECTORS[name], xlabel="Epoch")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
    axes[0][0].set_ylabel(f"{SCORE}, Dhaka-AI validation")
    figure.tight_layout()
    figure.savefig(out)
    plt.close(figure)
    return out
