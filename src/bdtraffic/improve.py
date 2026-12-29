"""Training data for the improved detector: missing labels filled in, and more night photos.

Many training photos show a clear vehicle without a label, which teaches a detector to skip vehicles. A larger
detector adds the ones it is sure about. Validation and test photos are never touched.
"""

import json
import os
from pathlib import Path

import pandas as pd
import yaml

from . import CLASSES

SURE = 0.5  # lowest confidence for a new label
OVERLAP = 0.5  # a new box may cover at most this share of a labelled one, or the other way round
RARE = ("leguna",)
BATCH = 16  # photos opened at the same time
COLUMNS = ["photo", "type", "x", "y", "w", "h", "conf"]


def corners(box) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def shared(a, b) -> float:
    """The overlap as a share of the smaller box. Boxes are centre x, centre y, width and height."""
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = corners(a), corners(b)
    area = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    return area / max(min(a[2] * a[3], b[2] * b[3]), 1e-12)


def missing(labelled: list, found: list[tuple[int, float, tuple]]) -> list[tuple[int, float, tuple]]:
    """The sure detections (type, confidence, box) that no label covers, best first and without repeats."""
    taken, new = list(labelled), []
    for kind, conf, box in sorted(found, key=lambda f: -f[1]):
        if conf >= SURE and all(shared(box, other) <= OVERLAP for other in taken):
            taken.append(box)
            new.append((kind, conf, box))
    return new


def read_labels(data: Path, photo: str) -> list[list[str]]:
    return [line.split() for line in (data / "labels" / f"{Path(photo).stem}.txt").read_text().splitlines()]


def read_list(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").split("\n") if line]


def detect(weights: Path, photos: list[str], device="cpu"):
    """Yield each photo with its detections. Ultralytics opens a whole list at once, so pass a few photos at a time."""
    from ultralytics import YOLO

    model = YOLO(weights)
    for start in range(0, len(photos), BATCH):
        few = photos[start : start + BATCH]
        results = model.predict(few, conf=SURE, agnostic_nms=True, device=device, verbose=False)
        for photo, result in zip(few, results, strict=True):
            boxes = result.boxes
            rows = zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xywhn.tolist(), strict=True)
            yield photo, [(int(kind), conf, tuple(box)) for kind, conf, box in rows]


def find_missing(weights: Path, data: Path, device="cpu") -> pd.DataFrame:
    rows = []
    for photo, found in detect(weights, read_list(data / "train_both.txt"), device):
        labelled = [tuple(map(float, line[1:])) for line in read_labels(data, photo)]
        rows += [(Path(photo).stem, CLASSES[kind], *box, conf) for kind, conf, box in missing(labelled, found)]
    return pd.DataFrame(rows, columns=COLUMNS)


def trust(weights: Path, data: Path, device="cpu") -> float | None:
    """The share of sure detections on Dhaka-AI validation that are labelled there.

    The model never trained on these photos. The true share of correct ones is a little higher, because a few
    vehicles have no label here either.
    """
    total = new = 0
    for photo, found in detect(weights, read_list(data / "val_dhaka_ai.txt"), device):
        labelled = [tuple(map(float, line[1:])) for line in read_labels(data, photo)]
        total, new = total + len(found), new + len(missing(labelled, found))
    return 1 - new / total if total else None


def build(data: Path, added: pd.DataFrame) -> dict[str, int]:
    """Write improved/ and improved.yaml into the dataset folder. Night photos and rare types are shown twice."""
    data = Path(data).absolute()
    photos, night = read_list(data / "train_both.txt"), set(read_list(data / "train_night.txt"))
    out = data / "improved"
    for name in ("images", "labels"):
        (out / name).mkdir(parents=True, exist_ok=True)
    extra = {name: list(rows.itertuples()) for name, rows in added.groupby("photo")}
    listed, twice = [], 0
    for photo in photos:
        name, lines = Path(photo).stem, read_labels(data, photo)
        lines += [
            [str(CLASSES.index(r.type)), *(f"{v:.6f}" for v in (r.x, r.y, r.w, r.h))] for r in extra.get(name, [])
        ]
        (out / "labels" / f"{name}.txt").write_text("".join(" ".join(line) + "\n" for line in lines))
        link = out / "images" / Path(photo).name
        if not link.exists():
            os.link(photo, link)
        again = photo in night or any(CLASSES[int(line[0])] in RARE for line in lines)
        listed += [link.as_posix()] * (2 if again else 1)
        twice += again
    (data / "train_improved.txt").write_text("\n".join(listed) + "\n", encoding="utf-8")
    settings = yaml.safe_load((data / "both.yaml").read_text(encoding="utf-8")) | {"train": "train_improved.txt"}
    (data / "improved.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return {"photos": len(photos), "shown_twice": twice, "listed": len(listed), "new_labels": len(added)}


def draw_examples(data: Path, added: pd.DataFrame, out: Path, number: int = 12) -> None:
    """Photos with their labels in gray and the new ones in green, evenly spaced through the list."""
    import cv2

    names = sorted(added["photo"].unique())
    for i, name in enumerate(names[:: max(1, len(names) // number)][:number]):
        photo = cv2.imread(str(data / "images" / f"{name}.jpg"))
        height, width = photo.shape[:2]
        old = [(tuple(map(float, line[1:])), "") for line in read_labels(data, name)]
        new = [((r.x, r.y, r.w, r.h), f"{r.type} {r.conf:.2f}") for r in added[added["photo"] == name].itertuples()]
        for boxes, colour in ((old, (190, 190, 190)), (new, (0, 220, 0))):
            for box, text in boxes:
                x1, y1, x2, y2 = (round(v * s) for v, s in zip(corners(box), (width, height) * 2, strict=True))
                cv2.rectangle(photo, (x1, y1), (x2, y2), colour, 2)
                cv2.putText(photo, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        cv2.imwrite(str(out / f"added_{i:02}.jpg"), photo)


def prepare(weights: Path, data: Path, out: Path, earlier: Path | None = None, device="cpu") -> dict:
    """Find the missing labels, or reuse those of an earlier session, and build the dataset."""
    data, out = Path(data).absolute(), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    file, saved = out / "added.csv", next(Path(earlier).rglob("added.csv"), None) if earlier else None
    if not file.exists() and saved:  # a resumed run must see the same labels
        file.write_bytes(saved.read_bytes())
    if not file.exists():
        find_missing(weights, data, device).to_csv(file, index=False)
        (out / "trust.json").write_text(json.dumps({"labelled_share": trust(weights, data, device)}))
    added = pd.read_csv(file)
    draw_examples(data, added, out)
    by_type = {name: int((added["type"] == name).sum()) for name in CLASSES}
    return build(data, added) | {"by_type": by_type}
