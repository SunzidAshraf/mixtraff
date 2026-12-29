"""Online demo: upload a short clip, get tracked vehicles and a count by type.

Set BDTRAFFIC_WEIGHTS to the detector file.
"""

import os
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

from bdtraffic.count import report
from bdtraffic.draw import draw
from bdtraffic.track import run

WEIGHTS = Path(os.environ.get("BDTRAFFIC_WEIGHTS", "best.pt"))
LONGEST = 20  # seconds
DETECTOR = {"conf": 0.1, "agnostic_nms": True}


def process(video: str, tracker: str, height: float):
    if not video:
        raise gr.Error("Upload a clip first.")
    source = cv2.VideoCapture(video)
    frames, fps = source.get(cv2.CAP_PROP_FRAME_COUNT), source.get(cv2.CAP_PROP_FPS) or 30
    w, h = source.get(cv2.CAP_PROP_FRAME_WIDTH), source.get(cv2.CAP_PROP_FRAME_HEIGHT)
    source.release()
    if frames / fps > LONGEST:
        raise gr.Error(f"The clip is {frames / fps:.0f} seconds long. The limit is {LONGEST}.")
    folder = Path(tempfile.mkdtemp())
    run(WEIGHTS, Path(video), tracker, {}, DETECTOR, folder)
    tracks = pd.read_csv(folder / f"{tracker}.csv")
    line = (0.0, h * height / 100), (w, h * height / 100)
    counts = report(tracks, *line).rename(columns={"line": "Crossed the line", "unique_ids": "Seen in total"})
    return str(draw(Path(video), tracks, folder / "tracked.mp4", line)), counts.rename_axis("Type").reset_index()


demo = gr.Interface(
    process,
    [
        gr.Video(label=f"Traffic clip, up to {LONGEST} seconds"),
        gr.Dropdown(["botsort", "bytetrack", "ocsort"], value="botsort", label="Tracker"),
        gr.Slider(10, 90, value=60, label="Counting line, % from the top"),
    ],
    [gr.Video(label="Tracked vehicles"), gr.Dataframe(label="Count")],
    title="Bangladeshi traffic counter",
    description="Counts rickshaws, CNGs, buses, cars, motorbikes and other vehicles. Blur faces and number plates "
    "before you share a result.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
