import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from bdtraffic import CLASSES, config, improve, night
from bdtraffic.cli import main

CONFIGS = Path(__file__).parents[1] / "configs"


def test_only_sure_boxes_that_no_label_covers_are_added():
    labelled = [(0.3, 0.3, 0.2, 0.2)]
    found = [
        (3, 0.9, (0.31, 0.3, 0.2, 0.2)),  # the labelled vehicle
        (3, 0.9, (0.3, 0.3, 0.05, 0.05)),  # a part of it
        (0, 0.6, (0.7, 0.71, 0.2, 0.2)),  # new, but less sure than the next one
        (1, 0.8, (0.7, 0.7, 0.2, 0.2)),
        (4, 0.4, (0.1, 0.9, 0.1, 0.1)),  # not sure enough
        (4, 0.5, (0.42, 0.3, 0.1, 0.1)),  # beside the labelled one, sharing 30%
    ]
    assert [(kind, conf) for kind, conf, _ in improve.missing(labelled, found)] == [(1, 0.8), (4, 0.5)]


@pytest.fixture
def copy(data, tmp_path):
    import shutil

    folder = shutil.copytree(data, tmp_path / "data")
    for path in (*folder.glob("*.txt"), *folder.glob("*.yaml")):  # the lists hold full paths
        path.write_text(path.read_text().replace(data.absolute().as_posix(), folder.absolute().as_posix()))
    return folder


def test_new_labels_go_only_into_the_improved_training_photos(copy):
    before = {p.name: p.read_text() for p in (copy / "labels").iterdir()}
    photos = improve.read_list(copy / "train_both.txt")
    night = improve.read_list(copy / "train_night.txt")
    name = Path(next(p for p in photos if p not in night)).stem
    added = pd.DataFrame([(name, "bus", 0.5, 0.5, 0.1, 0.1, 0.9)], columns=improve.COLUMNS)
    counts = improve.build(copy, added)

    assert {p.name: p.read_text() for p in (copy / "labels").iterdir()} == before
    improved = (copy / "improved" / "labels" / f"{name}.txt").read_text().splitlines()
    assert len(improved) == 4 and improved[-1].split()[0] == str(CLASSES.index("bus"))
    listed = improve.read_list(copy / "train_improved.txt")
    assert counts["listed"] == len(listed) == len(photos) + counts["shown_twice"]
    assert {Path(p).name for p in listed} == {Path(p).name for p in photos}
    assert all(sum(Path(p).name == Path(n).name for p in listed) == 2 for n in night) and night
    settings = yaml.safe_load((copy / "improved.yaml").read_text())
    assert (settings["train"], settings["val"]) == ("train_improved.txt", "val_dhaka_ai.txt")


def test_yolo_reads_the_new_labels(copy):
    from ultralytics.data.dataset import YOLODataset

    photo = Path(improve.read_list(copy / "train_both.txt")[0]).stem
    improve.build(copy, pd.DataFrame([(photo, "bus", 0.5, 0.5, 0.1, 0.1, 0.9)], columns=improve.COLUMNS))
    names = yaml.safe_load((copy / "improved.yaml").read_text())
    dataset = YOLODataset(img_path=str(copy / "train_improved.txt"), data=names, augment=False, imgsz=64)
    assert {len(label["cls"]) for label in dataset.labels if Path(label["im_file"]).stem == photo} == {4}


def test_an_earlier_list_of_new_labels_is_reused(copy, tmp_path):
    (tmp_path / "old" / "new_labels").mkdir(parents=True)
    photo = Path(improve.read_list(copy / "train_both.txt")[0]).stem
    row = pd.DataFrame([(photo, "car", 0.5, 0.5, 0.2, 0.2, 0.7)], columns=improve.COLUMNS)
    row.to_csv(tmp_path / "old" / "new_labels" / "added.csv", index=False)
    out = improve.prepare(Path("not-needed.pt"), copy, tmp_path / "new", tmp_path / "old")
    assert out["new_labels"] == 1 and out["by_type"]["car"] == 1
    assert (tmp_path / "new" / "added_00.jpg").exists()


def test_improved_changes_only_what_it_says():
    normal, improved = (config.load(name, CONFIGS)["train"] for name in ("coco", "improved"))
    assert {k for k in improved if improved[k] != normal.get(k)} == {"epochs", "imgsz", "batch", "hsv_v"}


def test_improved_needs_a_winner(tmp_path):
    with pytest.raises(SystemExit, match="--like"):
        main(["run", "improved", "--data", str(tmp_path), "--runs", str(tmp_path), "--configs", str(CONFIGS)])


def test_only_a_few_photos_are_opened_at_a_time(monkeypatch):
    """A whole list of 8,000 photos at once ran out of memory on Kaggle."""
    sizes = []

    class Model:
        def __init__(self, weights): ...

        def predict(self, photos, **_):
            sizes.append(len(photos))
            box = {"cls": torch.tensor([1.0]), "conf": torch.tensor([0.9])}
            return [
                SimpleNamespace(boxes=SimpleNamespace(**box, xywhn=torch.tensor([[0.5, 0.5, 0.25, 0.25]])))
                for _ in photos
            ]

    monkeypatch.setattr("ultralytics.YOLO", Model)
    photos = [f"{i}.jpg" for i in range(2 * improve.BATCH + 3)]
    found = list(improve.detect(Path("any.pt"), photos))
    assert sizes == [improve.BATCH, improve.BATCH, 3]
    assert [photo for photo, _ in found] == photos and found[-1][1][0][2] == (0.5, 0.5, 0.25, 0.25)


def test_night_versions_are_added_beside_the_day_photos(copy, tmp_path):
    improve.build(copy, pd.DataFrame(columns=improve.COLUMNS))
    before = improve.read_list(copy / "train_improved.txt")
    counts = night.build(copy, 5, tmp_path / "examples")
    listed = improve.read_list(copy / "train_with_night.txt")
    new = listed[len(before) :]
    assert listed[: len(before)] == before and counts["night_versions"] == len(set(new)) == 5
    real = {Path(p).stem for p in improve.read_list(copy / "train_night.txt")}
    for path in map(Path, new):
        day = path.stem.removesuffix("_as_night")
        labels = copy / "improved" / "labels"
        assert day not in real
        assert (labels / f"{path.stem}.txt").read_text() == (labels / f"{day}.txt").read_text()
    assert yaml.safe_load((copy / "night.yaml").read_text())["val"] == "val_dhaka_ai.txt"
    assert len(list((tmp_path / "examples").iterdir())) == 5


def test_a_night_version_is_darker_and_has_lamps_on_the_car():
    day = np.full((400, 600, 3), 180, np.uint8)
    dark = night.to_night(day, [("car", 200, 200, 120, 80)] * 3, seed=1)
    assert dark.shape == day.shape and np.median(dark) < 100
    assert dark[200:280, 200:320].max() > 200 > np.percentile(dark[300:], 99)


@pytest.mark.slow
def test_improve_and_train_from_start_to_end(copy, tmp_path):
    from ultralytics import YOLO

    weights = tmp_path / "tiny.pt"
    model = YOLO("yolo26n.yaml")
    model.train(
        data=str(copy / "both.yaml"), epochs=1, imgsz=64, batch=8, workers=0, device="cpu", project=str(tmp_path)
    )
    model.save(weights)
    places = ["--data", str(copy)]
    main(["improve", "--weights", str(weights), *places, "--out", str(tmp_path / "new")])
    assert "labelled_share" in json.loads((tmp_path / "new" / "trust.json").read_text())

    change = {"train": {"epochs": 1, "imgsz": 96, "batch": 8, "workers": 0, "close_mosaic": 0}}
    runs, configs = tmp_path / "runs", ["--configs", str(CONFIGS)]
    main(
        ["run", "improved", "--like", "scratch", *places, "--runs", str(runs), *configs, "--change", json.dumps(change)]
    )
    assert YOLO(runs / "improved" / "weights" / "best.pt").overrides["imgsz"] == 96  # later steps read it from there
    main(["evaluate", "improved", *places, "--runs", str(runs), "--out", str(tmp_path / "results")])
    whole = json.loads((tmp_path / "results" / "improved" / "val.json").read_text())["val_dhaka_ai"]
    assert 0 <= whole["target_recall"] <= 1

    main(["night", *places, "--number", "4"])
    main(["run", "night", *places, "--runs", str(runs), *configs, "--change", json.dumps(change)])
    assert json.loads((runs / "night" / "config.json").read_text())["weights"].endswith("best.pt")
