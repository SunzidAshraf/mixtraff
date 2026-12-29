import json

import yaml
from PIL import Image

from bdtraffic.dataset import build, repeat_to


def photos(data, name):
    return (data / f"{name}.txt").read_text().split()


def test_splits_and_counts(data):
    counts = json.loads((data / "counts.json").read_text())
    assert counts["distill"] == 32  # every training photo
    assert counts["train_both"] == 28  # 16 from Dhaka-AI and 12 chosen from BNVD
    assert counts["train_dhaka_ai_repeated"] == counts["train_both"]
    assert counts["val_bnvd"] == counts["val_bnvd_day"] + counts["val_bnvd_night"] == 4


def test_no_photo_is_in_two_splits(data):
    train = set(photos(data, "train_both")) | {
        p.as_posix().replace("distill", "images") for p in (data / "distill").iterdir()
    }
    held_out = [set(photos(data, f"{s}_{d}")) for s in ("val", "test") for d in ("dhaka_ai", "bnvd")]
    assert all(not train & part for part in held_out)
    assert len(set.union(*held_out)) == sum(map(len, held_out))


def test_photos_shrink_but_never_grow(data):
    sizes = {Image.open(p).size for p in photos(data, "train_both")}
    assert sizes == {(160, 120), (90, 120)}


def test_yaml_files_train_on_one_list_and_check_on_dhaka_ai(data):
    both, single = (yaml.safe_load((data / f"{n}.yaml").read_text()) for n in ("both", "dhaka_ai_only"))
    assert both["val"] == single["val"] == "val_dhaka_ai.txt"
    assert all("dhaka_ai" in p for p in photos(data, single["train"].removesuffix(".txt")))
    assert len(both["names"]) == 10


def test_limit_keeps_night_photos(raw, tmp_path):
    counts = build(*raw, tmp_path / "small", size=64, limit=4)
    assert counts["distill"] == 8
    assert counts["val_dhaka_ai_night"] == 1


def test_repeat_to_is_exact_and_even():
    out = repeat_to(list("abc"), 10)
    assert len(out) == 10
    assert {out.count(x) for x in "abc"} == {3, 4}
    assert out == repeat_to(list("abc"), 10)


def test_yolo_keeps_the_repeated_photos(data):
    from ultralytics.data.dataset import YOLODataset

    names = yaml.safe_load((data / "dhaka_ai_only.yaml").read_text())
    dataset = YOLODataset(img_path=str(data / "train_dhaka_ai_repeated.txt"), data=names, augment=False, imgsz=64)
    assert len(dataset) == 28
    assert all(len(label["cls"]) == 3 for label in dataset.labels)
