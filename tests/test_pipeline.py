"""Trains, stops, resumes, scores, tracks and exports a tiny model on the CPU."""

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from bdtraffic import config, runs
from bdtraffic.cli import main

pytestmark = pytest.mark.slow
CONFIGS = Path(__file__).parents[1] / "configs"
SMALL = {"weights": "yolo26n.yaml", "train": {"epochs": 2, "imgsz": 64, "batch": 8, "workers": 0, "close_mosaic": 1}}


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    folder = tmp_path_factory.mktemp("work") / "runs"
    settings = config.load("scratch", CONFIGS, SMALL)
    assert runs.execute("tiny", settings, data, folder)
    assert runs.execute("tiny", settings, data, folder)  # finished, so it's skipped
    return folder


def test_training_leaves_weights_and_a_record(trained):
    assert runs.output_of("tiny", trained).name == "best.pt"
    assert "ultralytics" in json.loads((trained / "tiny" / "done.json").read_text())["packages"]


def test_resume_continues_from_the_last_epoch(data, tmp_path):
    from ultralytics import YOLO

    settings = config.load("scratch", CONFIGS, config.merge(SMALL, {"train": {"epochs": 3}}))
    folder = tmp_path / "runs"
    kept = tmp_path / "kept.pt"

    def keep(trainer):
        if trainer.epoch == 0:
            shutil.copyfile(trainer.last, kept)

    # An interrupted run: keep the checkpoint as it was after the first epoch
    model = YOLO(settings["weights"])
    model.add_callback("on_model_save", keep)
    model.train(data=str(data / "both.yaml"), project=str(folder), name="cut", device="cpu", **settings["train"])
    shutil.copyfile(kept, folder / "cut" / "weights" / "last.pt")
    table = folder / "cut" / "results.csv"
    table.write_text("\n".join(table.read_text().splitlines()[:2]) + "\n")

    assert runs.execute("cut", settings, data, folder)
    assert pd.read_csv(table).iloc[:, 0].tolist() == [1, 2, 3]


def test_scores_by_dataset_light_class_and_size(trained, data, tmp_path, capsys):
    main(["evaluate", "tiny", "--data", str(data), "--runs", str(trained), "--out", str(tmp_path)])
    assert "Best on Dhaka-AI validation: tiny" in capsys.readouterr().out
    results = json.loads((tmp_path / "tiny" / "val.json").read_text())
    assert set(results) == {f"val_{d}{part}" for d in ("dhaka_ai", "bnvd") for part in ("", "_day", "_night")}
    whole = results["val_dhaka_ai"]
    assert whole["map_large"] is not None and whole["target_map"] is not None
    assert sum(c["boxes"] for c in whole["classes"].values()) == 4 * 3
    assert not (tmp_path / "tiny" / "test.json").exists()


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """Coloured boxes moving down over a gray road."""
    path = tmp_path_factory.mktemp("video") / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(12):
        frame = np.full((240, 320, 3), 128, np.uint8)
        cv2.rectangle(frame, (60, 10 + 10 * i), (120, 60 + 10 * i), (0, 0, 255), -1)
        writer.write(frame)
    writer.release()
    return path


def test_all_trackers_run(trained, video, tmp_path):
    # An untrained model rarely sees anything, so this checks that every tracker and variant starts and saves files
    from bdtraffic.track import run_all

    settings = config.load("tracking", CONFIGS, {"detector": {"imgsz": 64, "conf": 0.001}})
    out = run_all(runs.output_of("tiny", trained), video, settings, tmp_path, extra=True)
    assert len(out) == 10 and (out["frames"] == 12).all()
    assert len(list(tmp_path.glob("*.txt"))) == len(list(tmp_path.glob("*.csv"))) == 10


def test_a_misspelt_tracker_setting_is_refused(tmp_path):
    from bdtraffic.track import tracker_file

    with pytest.raises(ValueError, match="buffer"):
        tracker_file("x", {"from": "botsort", "buffer": 60}, tmp_path)
