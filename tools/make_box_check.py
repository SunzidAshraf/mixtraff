"""Make the page for checking true boxes by eye, for the clips and seconds in configs/truth.yaml.

    python tools/make_box_check.py data/clips/30fps --tracks data/clips/tracking_original/{clip}/botsort.csv \
        data/clips/tracking_older_detector/{clip}/bytetrack.csv --weights weights/improved.pt weights/coco_dinov3.pt \
        --out data/clips/truth

Two detectors and two trackers make the draft, so that it leans less towards one tracker that is scored later.
Open <out>/index.html in a browser. `tools/score_boxes.py` reads the file the page saves.
"""

import argparse
import json
from hashlib import sha1
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from bdtraffic.truth import draft_boxes, fuse, in_zone

NAMES = {"day_footbridge": "Day, footbridge", "day_main_road": "Day, main road", "night_main_road": "Night, main road"}
FEWEST = 8  # a vehicle is drafted when it is in the zone for at least this many frames


def frames_of(video: Path, first: int, last: int):
    film = cv2.VideoCapture(str(video))
    for number in range(1, last + 1):
        ok, picture = film.read()
        if not ok:
            return
        if number >= first:
            yield number, picture


def detect(weights: Path, video: Path, first: int, last: int) -> pd.DataFrame:
    from ultralytics import YOLO

    model = YOLO(weights)
    rows = []
    for frame, picture in frames_of(video, first, last):
        found = model.predict(picture, imgsz=1280, conf=0.05, agnostic_nms=True, verbose=False)[0].boxes
        for (x1, y1, x2, y2), conf, kind in zip(
            found.xyxy.tolist(), found.conf.tolist(), found.cls.tolist(), strict=True
        ):
            rows.append((frame, x1, y1, x2 - x1, y2 - y1, conf, model.names[int(kind)]))
    return pd.DataFrame(rows, columns=["frame", "x", "y", "w", "h", "conf", "type"])


def remarks(vehicles: list[dict]) -> None:
    """Add a hint to drafts that are likely to be wrong."""
    for v in vehicles:
        a = np.array(v["boxes"])
        if len(a) < 20:
            v["note"] = "Seen only for a short time. It may be a false one, or part of another vehicle."
        for o in vehicles:
            low, high = max(v["start"], o["start"]), min(v["start"] + len(a), o["start"] + len(o["boxes"]))
            if o is v or high - low < 0.6 * len(a):
                continue
            p, q = a[low - v["start"] : high - v["start"]], np.array(o["boxes"])[low - o["start"] : high - o["start"]]
            size = np.minimum(p[:, :2] + p[:, 2:], q[:, :2] + q[:, 2:]) - np.maximum(p[:, :2], q[:, :2])
            inside = np.clip(size, 0, None).prod(1) / p[:, 2:].prod(1)
            if np.median(inside) > 0.8:
                v["note"] = f"This box is mostly inside vehicle {o['id']}. Is it part of it, or the same one?"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", type=Path)
    p.add_argument("--tracks", nargs="+", required=True, help="tracker results, with {clip} in place of the name")
    p.add_argument("--weights", type=Path, nargs=2, required=True)
    p.add_argument("--zones", type=Path, default=Path("configs/truth.yaml"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    clips = {}
    for clip, part in yaml.safe_load(a.zones.read_text(encoding="utf-8")).items():
        (first, last), zone, video = part["frames"], part["zone"], a.videos / f"{clip}.mp4"
        boxes = []
        for weights in a.weights:
            saved = a.out / "detections" / f"{clip}_{weights.stem}.csv"
            if not saved.exists():
                saved.parent.mkdir(parents=True, exist_ok=True)
                detect(weights, video, first - 10, last + 10).to_csv(saved, index=False)
            boxes.append(pd.read_csv(saved))
        near = [pd.read_csv(path.format(clip=clip)) for path in a.tracks]
        near = [t[t["frame"].between(first - 10, last + 10)] for t in near]
        drafts = draft_boxes(near, fuse(*boxes), first, last)
        drafts = [v for v in drafts if in_zone(v["boxes"], zone).sum() >= FEWEST and v["detected"] >= FEWEST]
        for number, v in enumerate(drafts, 1):
            v["id"] = number
        remarks(drafts)

        (a.out / clip).mkdir(parents=True, exist_ok=True)
        for frame, picture in frames_of(video, first, last):
            if "night" in clip:
                picture = (255 * (picture / 255) ** 0.65).astype(np.uint8)
            cv2.imwrite(str(a.out / clip / f"{frame}.jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 82])
        size = [picture.shape[1], picture.shape[0]]
        clips[clip] = {"name": NAMES.get(clip, clip), "frames": [first, last], "zone": zone, "vehicles": drafts}
        print(f"{clip}: {len(drafts)} vehicles, {sum('note' in v for v in drafts)} with a hint")

    version = sha1(json.dumps(clips, sort_keys=True).encode()).hexdigest()[:8]
    data = json.dumps({"version": version, "size": size, "clips": clips}, separators=(",", ":"))
    page = Path(__file__).with_name("box_check.html").read_text(encoding="utf-8")
    (a.out / "index.html").write_text(page.replace("/*DATA*/", data), encoding="utf-8")
    (a.out / "drafts.json").write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main()
