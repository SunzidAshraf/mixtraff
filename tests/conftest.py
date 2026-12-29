"""A small made-up dataset in the same layout as the real one."""

import random

import pandas as pd
import pytest
from PIL import Image, ImageDraw

from bdtraffic import CLASSES

COLOURS = ["red", "green", "blue", "yellow", "white", "orange", "purple", "cyan", "pink", "brown"]


@pytest.fixture(scope="session")
def raw(tmp_path_factory):
    """Prepared labels and both source folders: 24 photos each, 16 train, 4 val and 4 test."""
    root = tmp_path_factory.mktemp("raw")
    prepared, source = root / "prepared", root / "input"
    folders = {
        "dhaka_ai": source / "a" / "Final Train Dataset",
        "bnvd": source / "b" / "ODS_New" / "images",
    }
    (prepared / "labels").mkdir(parents=True)
    (prepared / "classes.txt").write_text("\n".join(CLASSES))
    rng, rows = random.Random(0), []
    for dataset, folder in folders.items():
        folder.mkdir(parents=True)
        for i in range(24):
            photo = Image.new("RGB", (320, 240) if i % 2 else (90, 120), "gray")
            draw, lines = ImageDraw.Draw(photo), []
            for kind in rng.sample(range(10), 3):
                w, h, x, y = 0.3, 0.3, rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
                box = [(x - w / 2) * photo.width, (y - h / 2) * photo.height]
                draw.rectangle([*box, box[0] + w * photo.width, box[1] + h * photo.height], fill=COLOURS[kind])
                lines.append(f"{kind} {x:.5f} {y:.5f} {w} {h}")
            name = f"{dataset}_{i}"
            photo.save(folder / f"{i}.png")
            (prepared / "labels" / f"{name}.txt").write_text("\n".join(lines))
            split = "train" if i < 16 else "val" if i < 20 else "test"
            rows.append(
                (dataset, f"{i}.png", name, split, split == "train" and (dataset == "dhaka_ai" or i < 12), i % 4 == 0)
            )
    rows.append(("bnvd", "missing.png", "bnvd_missing", "dropped_too_close", False, False))
    columns = ["dataset", "file", "name", "split", "fine_tune", "night_view"]
    pd.DataFrame(rows, columns=columns).to_csv(prepared / "images.csv", index=False)
    return prepared, source


@pytest.fixture(scope="session")
def data(raw, tmp_path_factory):
    from bdtraffic.dataset import build

    out = tmp_path_factory.mktemp("yolo") / "data"
    build(*raw, out, size=160)
    return out
