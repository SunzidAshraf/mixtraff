import cv2
import numpy as np
import pytest
from test_count import tracks

from bdtraffic import demo


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for _ in range(4):
        writer.write(np.zeros((480, 640, 3), np.uint8))
    writer.release()
    return path


def test_a_vehicle_that_crosses_is_counted_and_saved(clip, tmp_path, monkeypatch):
    def run(weights, video, name, changes, detector, out, device):
        out.mkdir()
        tracks((1, "bus", 300, [200, 230, 260, 300]), (2, "car", 400, [50, 60, 70, 80])).to_csv(
            out / f"{name}.csv", index=False
        )

    monkeypatch.setattr(demo, "run", run)
    video, counts = demo.process(clip, tmp_path / "out", "unused.pt", height=50)
    counts = counts.set_index("Type")
    assert counts.loc["bus", "Crossed the line"] == 1
    assert counts.loc["car", "Crossed the line"] == 0
    assert counts.loc["total", "Seen in total"] == 2
    assert video.exists() and (tmp_path / "out" / "counts.csv").exists()


def test_long_and_broken_clips_are_refused(clip, tmp_path):
    with pytest.raises(ValueError, match="The limit is 0"):
        demo.process(clip, tmp_path / "out", "unused.pt", longest=0.1)
    (tmp_path / "broken.mp4").write_text("no video")
    with pytest.raises(ValueError, match="Can't open broken.mp4"):
        demo.process(tmp_path / "broken.mp4", tmp_path / "out", "unused.pt")
