"""From one clip to a tracked video and a count by type. The web demo and the Colab notebook both use this."""

from pathlib import Path

import cv2
import pandas as pd

from .count import report
from .draw import draw
from .track import run

DETECTOR = {"conf": 0.1, "agnostic_nms": True}  # as in configs/tracking.yaml


def process(
    video: Path,
    out: Path,
    weights: Path,
    tracker="botsort",
    height: float = 60,
    longest: float | None = None,
    device="cpu",
) -> tuple[Path, pd.DataFrame]:
    """Count at a level line, `height` percent from the top. `longest` is the time limit in seconds."""
    source = cv2.VideoCapture(str(video))
    if not source.isOpened():
        raise ValueError(f"Can't open {Path(video).name}")
    frames, fps = source.get(cv2.CAP_PROP_FRAME_COUNT), source.get(cv2.CAP_PROP_FPS) or 30
    w, h = source.get(cv2.CAP_PROP_FRAME_WIDTH), source.get(cv2.CAP_PROP_FRAME_HEIGHT)
    source.release()
    if longest and frames / fps > longest:
        raise ValueError(f"The clip is {frames / fps:.0f} seconds long. The limit is {longest:.0f}.")
    out = Path(out)
    run(weights, Path(video), tracker, {}, DETECTOR, out, device)
    tracks = pd.read_csv(out / f"{tracker}.csv")
    line = (0.0, h * height / 100), (w, h * height / 100)
    counts = report(tracks, *line).rename(columns={"line": "Crossed the line", "unique_ids": "Seen in total"})
    counts = counts.rename_axis("Type").reset_index()
    counts.to_csv(out / "counts.csv", index=False)
    return draw(Path(video), tracks, out / "tracked.mp4", line), counts
