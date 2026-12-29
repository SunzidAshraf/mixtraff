from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from bdtraffic import blur

SIZE = (320, 240)


def pattern() -> np.ndarray:
    """Fine black and white squares, so that any lost detail shows."""
    return np.repeat((np.indices((SIZE[1], SIZE[0])).sum(0) // 2 % 2 * 255)[..., None], 3, 2).astype(np.uint8)


def contrast(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    return float(image[y1:y2, x1:x2].std())


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "raw.mp4"
    process = blur.writer(path, SIZE, 10)
    for _ in range(9):
        process.stdin.write(pattern().tobytes())
    process.stdin.close()
    assert process.wait() == 0
    return path


class Model:
    """Finds two people and a dog, in its second look only. The second person is a doubtful one."""

    names = {0: "person", 1: "dog"}
    looks = 0

    def predict(self, image, **_):
        self.looks += 1
        found = [[100.0, 60, 140, 180], [200, 60, 240, 180], [200, 60, 240, 180]] if self.looks == 2 else []
        boxes = {"xyxy": found, "cls": [0, 1, 0][: len(found)], "conf": [0.9, 0.9, 0.06][: len(found)]}
        return [SimpleNamespace(boxes=SimpleNamespace(**{k: torch.tensor(v) for k, v in boxes.items()}))]


def test_only_people_and_vehicles_with_plates_are_hidden():
    box = (100, 60, 200, 260)
    assert blur.zone("dog", box) is None and blur.zone("rickshaw", box) is None
    x1, y1, x2, y2, block = blur.zone("person", box)
    assert (x1, x2) == (100, 200) and y1 < 60 and y2 == pytest.approx(120) and block > 10
    assert blur.zone("car", box)[1] == pytest.approx(190)  # only the lower part
    assert blur.zone("motorcycle", box) == blur.zone("motorbike", box)


def test_a_far_vehicle_is_left_alone():
    assert blur.zone("bus", (0, 0, 60, 90)) is None
    assert blur.zone("motorbike", (0, 0, 60, 90)) and blur.zone("motorbike", (0, 0, 30, 60)) is None


def test_a_partly_hidden_person_is_covered_completely():
    assert blur.head(100, 60, 140, 100)[3] == 100


def test_more_is_covered_when_the_picture_cuts_a_person_off():
    box = (100, 60, 200, 240)
    assert blur.zone("person", box, height=1000)[3] == pytest.approx(114)
    assert blur.zone("person", box, height=240)[3] == pytest.approx(140)


def test_detail_is_lost_inside_the_area_only():
    image = pattern()
    out = blur.hide(image, [(100, 60, 140, 100, 8), (300, 200, 500, 400, 8), (-50, -50, -10, -10, 8)])
    assert contrast(out, 100, 60, 140, 100) < 30 < 100 < contrast(out, 10, 60, 90, 100)
    assert (image == pattern()).all()  # the input isn't changed


def test_the_coarsest_area_wins_in_any_order():
    areas = [(0, 0, 200, 200, 4), (50, 50, 90, 90, 12)]
    assert (blur.hide(pattern(), areas) == blur.hide(pattern(), areas[::-1])).all()


def test_frames_around_a_find_are_hidden_too(clip, tmp_path):
    areas, count = blur.find(clip, [Model()], {}, people_conf=0.1, every=3)
    assert count == 9 and areas["frame"].tolist() == [4]
    out = tmp_path / "out.mp4"
    assert blur.apply(clip, areas, out, hold=2) == 9
    seen = [contrast(image, 105, 65, 135, 95) < 60 for image in blur.frames(out)]
    assert seen == [False, True, True, True, True, True, False, False, False]
    assert all(contrast(image, 200, 60, 240, 100) > 60 for image in blur.frames(out))


def test_the_original_is_never_overwritten(clip):
    with pytest.raises(ValueError, match="own file name"):
        blur.apply(clip, pd.DataFrame(columns=blur.COLUMNS), clip)


def test_a_closer_look_searches_for_people_only(clip, tmp_path, monkeypatch):
    used = []

    class Sized(Model):
        def __init__(self, name):
            self.name = name

        def predict(self, image, **settings):
            used.append((self.name, settings["imgsz"]))
            return super().predict(image)

    monkeypatch.setattr("ultralytics.YOLO", Sized)
    config = {"people": "people.pt", "detector": {"imgsz": 1280}, "people_conf": 0.1, "every": 3, "hold": 0}
    blur.blur(clip, tmp_path / "out.mp4", config | {"closer_look": {"imgsz": 1920, "every": 4}}, "ours.pt")
    assert used == [("people.pt", 1280), ("ours.pt", 1280)] * 3 + [("people.pt", 1920)] * 3


def test_a_full_run_with_areas_added_by_hand(clip, tmp_path, monkeypatch):
    monkeypatch.setattr("ultralytics.YOLO", lambda name: Model())
    by_hand = tmp_path / "missed.csv"
    pd.DataFrame([(8, 9, 10, 10, 50, 50)], columns=["first", "last", "x1", "y1", "x2", "y2"]).to_csv(
        by_hand, index=False
    )
    config = {"people": "any.pt", "detector": {}, "people_conf": 0.1, "every": 1, "hold": 0}
    result = blur.blur(clip, tmp_path / "new" / "out.mp4", config, "ours.pt", by_hand=by_hand)
    assert result["frames"] == 9 and result["areas"] == 4
    last = list(blur.frames(tmp_path / "new" / "out.mp4"))[-1]
    assert contrast(last, 15, 15, 45, 45) < 60
    assert len(list((tmp_path / "new" / "out_check").glob("*.jpg"))) == 6
    assert cv2.VideoCapture(result["clip"]).get(cv2.CAP_PROP_FPS) == 10
