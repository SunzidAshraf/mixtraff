"""Score detectors by dataset, day and night, class and object size, and choose the best one."""

import json
from pathlib import Path

import pandas as pd

from . import TARGETS

LIGHT = ("", "_day", "_night")
CUT_OFF = 0.1  # the lowest confidence the trackers see


def summarise(metrics, boxes: dict[str, int]) -> dict:
    """Turn an Ultralytics result into plain numbers. A class with no boxes in the set has no score."""
    box, values = metrics.box, metrics.results_dict
    at = int((box.px >= CUT_OFF).argmax())
    classes = {
        metrics.names[c]: {"ap50": float(box.ap50[i]), "ap": float(box.ap[i]), "boxes": boxes.get(metrics.names[c], 0)}
        | {"recall": float(box.r_curve[i][at]), "precision": float(box.p_curve[i][at])}
        for i, c in enumerate(box.ap_class_index)
    }
    targets = [classes[name]["ap"] for name in TARGETS if name in classes]
    # Over all boxes of the main types together, so a type counts as much as its number of vehicles
    main = [classes[name] for name in TARGETS if name in classes]
    correct = sum(c["recall"] * c["boxes"] for c in main)
    reported = sum(c["recall"] * c["boxes"] / c["precision"] for c in main if c["precision"])
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map": float(box.map),
        "target_map": sum(targets) / len(targets) if targets else None,
        "target_recall": correct / max(1, sum(c["boxes"] for c in main)),
        "target_precision": correct / reported if reported else None,
        "map_small": values.get("metrics/mAP_small(B)"),
        "map_medium": values.get("metrics/mAP_medium(B)"),
        "map_large": values.get("metrics/mAP_large(B)"),
        "classes": classes,
    }


def count_boxes(photo_list: Path, names: list[str]) -> dict[str, int]:
    counts = dict.fromkeys(names, 0)
    for photo in photo_list.read_text(encoding="utf-8").split("\n"):
        if photo:
            label = Path(photo).parents[1] / "labels" / f"{Path(photo).stem}.txt"
            for line in label.read_text().splitlines():
                counts[names[int(line.split()[0])]] += 1
    return counts


def evaluate(weights: Path, name: str, data: Path, out: Path, split: str, device="cpu") -> dict:
    """Score one detector on every part of a split, at its training size, and save the numbers and plots."""
    from ultralytics import YOLO

    data, out = Path(data).absolute(), Path(out).absolute()
    results = {}
    for dataset in ("dhaka_ai", "bnvd"):
        for light in LIGHT:
            part = f"{split}_{dataset}{light}"
            if not (data / f"eval_{part}.yaml").exists():
                continue
            model = YOLO(weights)
            metrics = model.val(
                data=str(data / f"eval_{part}.yaml"),
                batch=16,
                device=device,
                save_json=True,  # needed for the scores by object size
                plots=not light,
                project=str(out),
                name=f"{name}/{part}",
                exist_ok=True,
                verbose=False,
            )
            boxes = count_boxes(data / f"{part}.txt", list(model.names.values()))
            photos = len((data / f"{part}.txt").read_text(encoding="utf-8").split())
            results[part] = {"photos": photos, **summarise(metrics, boxes)}
    (out / name).mkdir(parents=True, exist_ok=True)
    (out / name / f"{split}.json").write_text(json.dumps(results, indent=2))
    return results


def table(out: Path, split: str) -> pd.DataFrame:
    """One row per detector and part of the split."""
    rows = []
    for path in sorted(Path(out).glob(f"*/{split}.json")):
        for part, result in json.loads(path.read_text()).items():
            row = {"detector": path.parent.name, "part": part, **{k: v for k, v in result.items() if k != "classes"}}
            row |= {f"ap_{name}": values["ap"] for name, values in result["classes"].items()}
            rows.append(row)
    return pd.DataFrame(rows)


def choose(out: Path) -> str:
    """The detector with the best mAP@0.5:0.95 on Dhaka-AI validation."""
    scores = table(out, "val").query("part == 'val_dhaka_ai'")
    if scores.empty:
        raise FileNotFoundError(f"No validation scores in {out}. Run `bdtraffic evaluate` first.")
    return scores.loc[scores["map"].idxmax(), "detector"]
