"""Run Ultralytics trackers on a video and save the tracks.

Each tracker writes two files: `<tracker>.txt` in MOTChallenge format for scoring, and `<tracker>.csv`, which also
has the vehicle type, for counting.
"""

import json
import time
from pathlib import Path

import pandas as pd
import yaml

COLUMNS = ["frame", "id", "x", "y", "w", "h", "conf", "type"]


def tracker_file(name: str, changes: dict, folder: Path) -> str:
    """The tracker's settings file: the Ultralytics default, or a copy with changes."""
    changes = dict(changes)
    original = changes.pop("from", name)
    if not changes:
        return f"{original}.yaml"
    import ultralytics

    settings = yaml.safe_load(
        (Path(ultralytics.__file__).parent / "cfg" / "trackers" / f"{original}.yaml").read_text(encoding="utf-8")
    )
    unknown = set(changes) - set(settings)
    if unknown:
        raise ValueError(f"{original} has no setting called {', '.join(sorted(unknown))}")
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(settings | changes, sort_keys=False), encoding="utf-8")
    return str(path)


def save_tracks(rows: list[tuple], out: Path, name: str) -> pd.DataFrame:
    tracks = pd.DataFrame(rows, columns=COLUMNS)
    tracks.to_csv(out / f"{name}.csv", index=False, float_format="%.3f")
    mot = tracks.drop(columns="type").assign(a=-1, b=-1, c=-1)
    mot.to_csv(out / f"{name}.txt", index=False, header=False, float_format="%.3f")
    return tracks


def run(weights: Path, video: Path, name: str, changes: dict, detector: dict, out: Path, device="cpu") -> dict:
    """Track one video. Speed covers reading, detection and tracking, but not start-up or drawing."""
    from ultralytics import YOLO

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)  # a new model for each tracker, so no state carries over
    rows, frames, start = [], 0, 0.0
    for frames, result in enumerate(
        model.track(
            str(video), stream=True, tracker=tracker_file(name, changes, out), device=device, verbose=False, **detector
        ),
        start=1,
    ):
        if frames == 1:
            start = time.perf_counter()  # the first frame includes loading the model
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue
        corners = boxes.xyxy.cpu().numpy()
        for box, i, conf, kind in zip(corners, boxes.id.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), strict=True):
            x1, y1, x2, y2 = map(float, box)
            rows.append((frames, int(i), x1, y1, x2 - x1, y2 - y1, conf, model.names[int(kind)]))
    seconds = time.perf_counter() - start
    tracks = save_tracks(rows, out, name)
    return {"tracker": name, "frames": frames, "fps": (frames - 1) / seconds, "ids": int(tracks["id"].nunique())}


def run_all(weights: Path, video: Path, config: dict, out: Path, device="cpu", extra: bool = False) -> pd.DataFrame:
    trackers = config["trackers"] | (config["extra"] if extra else {})
    results = [
        run(weights, video, name, changes, config["detector"], out, device) for name, changes in trackers.items()
    ]
    (Path(out) / "speed.json").write_text(json.dumps(results, indent=2))
    return pd.DataFrame(results)
