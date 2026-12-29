"""Export a detector to ONNX and check that it finds the same vehicles as the original."""

import json
import shutil
from pathlib import Path


def matched(first, second, min_iou: float = 0.9) -> tuple[int, int]:
    """How many boxes of the first result have a box of the same type in the second, and how many there are."""
    from ultralytics.utils.metrics import box_iou

    if len(first) == 0 or len(second) == 0:
        return 0, len(first)
    overlap = box_iou(first.xyxy, second.xyxy) * (first.cls[:, None] == second.cls[None])
    return int((overlap.max(1).values >= min_iou).sum()), len(first)


def export(weights: Path, photos: list[Path], out: Path) -> dict:
    """Compare both ways, so missing and extra boxes both lower the agreement. Speeds are for this computer's CPU."""
    from ultralytics import YOLO

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    copy = out / Path(weights).name
    shutil.copyfile(weights, copy)
    imgsz = YOLO(copy).overrides["imgsz"]  # the training size
    onnx = YOLO(copy).export(format="onnx", imgsz=imgsz, simplify=False)

    settings = {"imgsz": imgsz, "device": "cpu", "verbose": False, "conf": 0.25, "rect": False}
    models = {"original": YOLO(copy), "onnx": YOLO(onnx, task="detect")}
    results = {name: [model.predict(str(p), **settings)[0] for p in photos] for name, model in models.items()}
    same = total = 0
    for a, b in zip(results["original"], results["onnx"], strict=True):
        for pair in ((a.boxes, b.boxes), (b.boxes, a.boxes)):
            found, boxes = matched(*pair)
            same, total = same + found, total + boxes

    def milliseconds(name: str) -> float:
        times = sorted(r.speed["inference"] for r in results[name][1:] or results[name])  # the first run is a warm-up
        return times[len(times) // 2]

    result = {
        "onnx": str(onnx),
        "photos": len(photos),
        "agreement": same / total if total else None,
        "original_ms": milliseconds("original"),
        "onnx_ms": milliseconds("onnx"),
    }
    (out / "export.json").write_text(json.dumps(result, indent=2))
    return result
