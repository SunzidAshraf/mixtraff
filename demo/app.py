"""Online demo: upload a short clip, get tracked vehicles and a count by type.

Set BDTRAFFIC_WEIGHTS to the detector file.
"""

import os
import tempfile
from pathlib import Path

import gradio as gr
import torch

from bdtraffic.demo import process

WEIGHTS = Path(os.environ.get("BDTRAFFIC_WEIGHTS", "best.pt"))
LONGEST = 20  # seconds


def answer(video: str, tracker: str, height: float):
    if not video:
        raise gr.Error("Upload a clip first.")
    device = 0 if torch.cuda.is_available() else "cpu"
    try:
        path, counts = process(Path(video), Path(tempfile.mkdtemp()), WEIGHTS, tracker, height, LONGEST, device)
    except ValueError as problem:
        raise gr.Error(str(problem)) from problem
    return str(path), counts


demo = gr.Interface(
    answer,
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
