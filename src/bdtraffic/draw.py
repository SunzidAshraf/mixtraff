"""Draw tracks and a running count on a video."""

import shutil
import subprocess
from pathlib import Path

import cv2
import pandas as pd

from . import CLASSES, TARGETS
from .count import Point, crossings, vehicle_types

# Blue, green, red order, as OpenCV expects
COLOURS = dict(
    zip(
        CLASSES,
        [(180, 105, 255), (80, 200, 80), (60, 60, 230), (230, 160, 50), (40, 210, 240)]
        + [(200, 200, 60), (40, 130, 250), (220, 110, 170), (130, 180, 60), (200, 200, 200)],
        strict=True,
    )
)


def playable(path: Path) -> Path:
    """Re-encode as H.264, which browsers can play. Without ffmpeg the video stays as it is."""
    if shutil.which("ffmpeg"):
        draft = path.with_name(f"{path.stem}_h264.mp4")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        subprocess.run([*command, "-movflags", "+faststart", str(draft)], check=True)
        draft.replace(path)
    return path


def draw(video: Path, tracks: pd.DataFrame, out: Path, line: tuple[Point, Point]) -> Path:
    """Each vehicle keeps one type for its whole track, the same one used for counting."""
    types = vehicle_types(tracks)
    crossed = crossings(tracks, *line)
    shown = crossed["type"].where(crossed["type"].isin(TARGETS), "other")
    boxes = {frame: rows for frame, rows in tracks.groupby("frame")}

    source = cv2.VideoCapture(str(video))
    if not source.isOpened():
        raise ValueError(f"Can't open {video}")
    size = int(source.get(cv2.CAP_PROP_FRAME_WIDTH)), int(source.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), source.get(cv2.CAP_PROP_FPS) or 30, size)
    scale = max(size) / 1600
    thick = max(1, round(2 * scale))

    def write(image, text: str, x: float, y: float, colour) -> None:
        for shade, width in (((0, 0, 0), 3 * thick), (colour, thick)):  # an outline keeps it readable
            cv2.putText(image, text, (round(x), round(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * scale, shade, width)

    frame = 0
    while True:
        more, image = source.read()
        if not more:
            break
        frame += 1
        cv2.line(image, *(tuple(round(v) for v in p) for p in line), (255, 255, 255), thick)
        for row in boxes[frame].itertuples() if frame in boxes else ():
            kind = types[row.id]
            corner = round(row.x), round(row.y)
            cv2.rectangle(image, corner, (round(row.x + row.w), round(row.y + row.h)), COLOURS[kind], thick)
            write(image, f"{kind} {row.id}", row.x, row.y - 5 * scale, COLOURS[kind])
        now = shown[crossed["frame"] <= frame]
        for i, name in enumerate((*TARGETS, "other"), start=1):
            write(image, f"{name}: {(now == name).sum()}", 15 * scale, 32 * i * scale, COLOURS[name])
        writer.write(image)
    source.release()
    writer.release()
    return playable(Path(out))
