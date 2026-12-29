import zipfile

import cv2
import numpy as np
from test_count import tracks

from bdtraffic import CLASSES
from bdtraffic.draft import draft
from bdtraffic.score import read_mot, score


def test_a_draft_is_a_cvat_archive_that_scoring_can_read(tmp_path):
    path = tracks((1, "bus", 300, [100, 110, 120, 130, 140, 150]), (2, "car", 500, [100, 110]))
    assert draft(path, tmp_path / "clip.zip") == 1  # the two-frame track is left out
    with zipfile.ZipFile(tmp_path / "clip.zip") as archive:
        assert set(archive.namelist()) == {"gt/gt.txt", "gt/labels.txt"}
        assert archive.read("gt/labels.txt").decode().split() == list(CLASSES)
    boxes = read_mot(tmp_path / "clip.zip")
    assert len(boxes) == 6 and set(boxes[7]) == {CLASSES.index("bus") + 1}
    mot = boxes[[0, 1, 2, 3, 4, 5]].assign(conf=1, a=-1, b=-1, c=-1)
    mot.to_csv(tmp_path / "same.txt", header=False, index=False)
    result = score(tmp_path / "clip.zip", {"same": tmp_path / "same.txt"}, 6, (640, 480))
    assert np.isclose(result["HOTA"][0], 100)


def test_charts_are_drawn_even_when_a_type_is_missing(tmp_path):
    import json

    from bdtraffic import plots

    for n, name in enumerate(("coco", "dinov3")):
        (tmp_path / "results" / name).mkdir(parents=True)
        classes = {k: {"ap": 0.3 + 0.1 * n} for k in CLASSES[: 9 + n]}
        parts = {f"val_{d}": {"map": 0.4 + 0.1 * n, "classes": classes} for d in ("dhaka_ai", "bnvd")}
        (tmp_path / "results" / name / "val.json").write_text(json.dumps(parts))
        (tmp_path / "runs" / name).mkdir(parents=True)
        log = "epoch, metrics/mAP50-95(B)\n" + "\n".join(f"{e},{0.1 * e}" for e in range(1, 5))
        (tmp_path / "runs" / name / "results.csv").write_text(log)
    for path in (
        plots.compare(tmp_path / "results", "val", tmp_path / "a.png"),
        plots.by_class(tmp_path / "results", "val", tmp_path / "b.png"),
        plots.learning(tmp_path / "runs", tmp_path / "c.png"),
    ):
        assert cv2.imread(str(path)).std() > 5
