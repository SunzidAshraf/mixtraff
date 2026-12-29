"""Hide faces and number plates in a clip, before it is uploaded or used in any experiment.

The head of every person is blurred until nothing is recognisable. Plates are too small to detect reliably from an
overbridge, so the lower part of every vehicle is softened just enough to make a plate unreadable. Softening more, or
the whole vehicle, makes detectors miss vehicles. The new file has no sound and no location data.
"""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

Box = tuple[float, float, float, float]
TWO_WHEELS = {"motorbike", "motorcycle"}
VEHICLES = {"car", "bus", "truck", "train", "cng", "easybike", "leguna", "other"}  # COCO may call a CNG a train
COLUMNS = ["frame", "x1", "y1", "x2", "y2", "block"]


def head(x1: float, y1: float, x2: float, y2: float, cut: bool = False) -> Box:
    """The top of a person, with a margin. A short, wide box is someone partly hidden: take all of it.

    If the person is `cut` off by the bottom of the picture, the head is a larger share of what is left.
    """
    w, h = x2 - x1, y2 - y1
    share = max(0.3 * h, 0.8 * w) if cut else 0.3 * h
    return x1, y1 - 0.05 * h, x2, y2 if h < 1.3 * w else y1 + share


def zone(name: str, box: Box, height: float = float("inf")) -> tuple | None:
    """The area to hide for one detected object, and the size of the blocks to use. `height` is the picture's."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if name == "person":  # a face ends up 1 to 3 blocks wide
        return *head(*box, cut=y2 >= height - 3), max(2.0, h / 20, w / 8)
    # A character is about a twentieth of a car's width, or a twelfth of a motorbike's: about 2 blocks high.
    # In a car under 70 pixels wide, or a motorbike under 35, it is about 3 pixels high, which can't be read anyway.
    if w >= 35 and name in TWO_WHEELS:
        return x1, y1 + 0.3 * h, x2, y2, max(2.5, w / 24)
    if w >= 70 and name in VEHICLES:
        return x1, y1 + 0.65 * h, x2, y2 + 0.03 * h, max(2.0, w / 50)
    return None


def hide(image: np.ndarray, areas: list[tuple]) -> np.ndarray:
    """A copy with every area (x1, y1, x2, y2, block) averaged into blocks, then smoothed.

    Blocks lose the detail for good, while a plain blur can be partly reversed. Where areas overlap, the coarsest wins.
    """
    out = image.copy()
    for *area, block in sorted(areas, key=lambda area: area[4]):
        x1, y1 = (max(0, round(v)) for v in area[:2])
        x2, y2 = min(image.shape[1], round(area[2])), min(image.shape[0], round(area[3]))
        if x2 <= x1 or y2 <= y1:
            continue
        cells = [max(1, round(side / block)) for side in (x2 - x1, y2 - y1)]
        small = cv2.resize(image[y1:y2, x1:x2], cells, interpolation=cv2.INTER_AREA)
        out[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    return out


def frames(video: Path) -> Iterator[np.ndarray]:
    source = cv2.VideoCapture(str(video))
    if not source.isOpened():
        raise ValueError(f"Can't open {video}")
    while (image := source.read()[1]) is not None:
        yield image
    source.release()


def find(
    video: Path, models: list, detector: dict, people_conf: float = 0, every: int = 1, device="cpu"
) -> tuple[pd.DataFrame, int]:
    """Every area to hide, and the number of frames. Frames count from 1."""
    rows, count = [], 0
    for count, image in enumerate(frames(video), start=1):
        if (count - 1) % every:
            continue
        for model in models:
            found = model.predict(image, device=device, verbose=False, **detector)[0].boxes
            for box, kind, conf in zip(found.xyxy.tolist(), found.cls.tolist(), found.conf.tolist(), strict=True):
                if model.names[int(kind)] == "person" and conf < people_conf:
                    continue
                if area := zone(model.names[int(kind)], tuple(box), image.shape[0]):
                    rows.append((count, *area))
    return pd.DataFrame(rows, columns=COLUMNS), count


def writer(out: Path, size: tuple[int, int], fps: float) -> subprocess.Popen:
    """An ffmpeg process that takes raw frames. High quality, so compression doesn't change the results."""
    from imageio_ffmpeg import get_ffmpeg_exe

    given = ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:.6f}", "-i", "-"]
    # H.264 needs even sides
    made = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p"]
    command = [get_ffmpeg_exe(), "-y", "-loglevel", "error", *given, *made, "-movflags", "+faststart", str(out)]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def apply(video: Path, areas: pd.DataFrame, out: Path, hold: int = 0) -> int:
    """Write the clip with every area hidden, also `hold` frames before and after it was found."""
    if Path(out).resolve() == Path(video).resolve():
        raise ValueError("The blurred clip needs its own file name")
    source = cv2.VideoCapture(str(video))
    fps = source.get(cv2.CAP_PROP_FPS) or 30
    source.release()
    by_frame = {frame: [row[1:] for row in rows.itertuples(index=False)] for frame, rows in areas.groupby("frame")}
    process, count = None, 0
    try:
        for count, image in enumerate(frames(video), start=1):
            if process is None:
                process = writer(Path(out), (image.shape[1], image.shape[0]), fps)
            near = [row for f in range(count - hold, count + hold + 1) for row in by_frame.get(f, ())]
            process.stdin.write(hide(image, near).tobytes())
    finally:
        if process:
            process.stdin.close()
            if process.wait():
                raise RuntimeError(f"ffmpeg could not write {out}")
    return count


def added(by_hand: Path) -> pd.DataFrame:
    """Areas from a CSV with the columns first, last (frames), x1, y1, x2, y2."""
    rows = [
        (frame, *box, max(2.0, (box[2] - box[0]) / 5))
        for first, last, *box in pd.read_csv(by_hand)[["first", "last", "x1", "y1", "x2", "y2"]].itertuples(index=False)
        for frame in range(int(first), int(last) + 1)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def check_sheet(video: Path, count: int, out: Path, photos: int = 6) -> None:
    """Full-size frames spread over the clip, to look through before uploading it."""
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(np.linspace(1, count, min(photos, count)).round().astype(int).tolist())
    for i, image in enumerate(frames(video), start=1):
        if i in wanted:
            cv2.imwrite(str(out / f"frame_{i:05d}.jpg"), image)


def blur(video: Path, out: Path, config: dict, weights: Path, by_hand: Path | None = None, device="cpu") -> dict:
    """Blur one clip and return a short summary."""
    from ultralytics import YOLO

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    models = [YOLO(config["people"]), YOLO(weights)]
    areas, count = find(video, models, config["detector"], config["people_conf"], config["every"], device)
    if look := config.get("closer_look"):  # people only
        larger = config["detector"] | {"imgsz": look["imgsz"]}
        more, _ = find(video, models[:1], larger, config["people_conf"], look["every"], device)
        areas = pd.concat([areas, more], ignore_index=True)
    areas.to_csv(out.with_suffix(".areas.csv"), index=False, float_format="%.1f")
    if by_hand:
        areas = pd.concat([areas, added(by_hand)], ignore_index=True)
    written = apply(video, areas, out, config["hold"])
    check_sheet(out, written, out.with_name(f"{out.stem}_check"))
    return {"clip": str(out), "frames": written, "areas": len(areas)}
