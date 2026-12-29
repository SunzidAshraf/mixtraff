"""Build the YOLO dataset from the prepared labels and the two original photo datasets.

Photos are shrunk once to the training size. YOLO would shrink them on every read anyway, and reading
full-size photos on Kaggle's four CPU cores is slower than training on them.
"""

import json
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, ImageOps

PHOTO_FOLDERS = {"dhaka_ai": ("Final Train Dataset", ""), "bnvd": ("ODS_New", "images")}


def find_folder(root: Path, name: str) -> Path:
    for folder, subfolders, _ in os.walk(root):
        if name in subfolders:
            return Path(folder) / name
    raise FileNotFoundError(f"Can't find '{name}' under {root}. Is the dataset attached?")


def shrink(source: Path, target: Path, size: int) -> None:
    if target.exists():
        return
    with Image.open(source) as photo:
        photo = ImageOps.exif_transpose(photo).convert("RGB")
        photo.thumbnail((size, size), Image.Resampling.LANCZOS)  # never enlarges
        draft = target.with_suffix(".part")
        photo.save(draft, "JPEG", quality=95)
    draft.replace(target)


def repeat_to(paths: list[str], length: int, seed: int = 42) -> list[str]:
    """Repeat a list to an exact length, so a smaller dataset trains for the same number of steps."""
    full, rest = divmod(length, len(paths))
    return paths * full + random.Random(seed).sample(paths, rest)


def build(prepared: Path, source: Path, out: Path, size: int = 960, limit: int | None = None) -> dict[str, int]:
    """Write images/, labels/, distill/, one list per split and one YAML per experiment into `out`.

    `limit` keeps only that many photos per dataset and split, for trial runs.
    """
    prepared, out = Path(prepared), Path(out).absolute()
    done = out / "counts.json"
    if done.exists():
        return json.loads(done.read_text())

    table = pd.read_csv(prepared / "images.csv")
    table = table[table["split"].isin(["train", "val", "test"])]
    if limit:
        # Night photos are few, so keep some of them in every part
        table = table.sort_values(["night_view", "name"], ascending=[False, True], kind="stable")
        groups = table.groupby(["dataset", "split", "night_view"], sort=False)
        table = table[groups.cumcount() < limit // 2]

    folders = {}
    for name in table["dataset"].unique():
        parent, child = PHOTO_FOLDERS[name]
        folders[name] = find_folder(Path(source), parent) / child
    for name in ("images", "labels", "distill"):
        (out / name).mkdir(parents=True, exist_ok=True)

    rows = list(table.itertuples())
    photos = [out / "images" / f"{row.name}.jpg" for row in rows]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(lambda r, p: shrink(folders[r.dataset] / r.file, p, size), rows, photos))

    lists: dict[str, list[str]] = {}
    for row, photo in zip(rows, photos, strict=True):
        shutil.copyfile(prepared / "labels" / f"{row.name}.txt", out / "labels" / f"{row.name}.txt")
        if row.split == "train":
            link = out / "distill" / photo.name
            if not link.exists():
                os.link(photo, link)
            used = ["train_both", f"train_{row.dataset}"] if row.fine_tune else []
            used += ["train_night"] if row.fine_tune and row.night_view else []
        else:
            part = f"{row.split}_{row.dataset}"
            used = [part, f"{part}_{'night' if row.night_view else 'day'}"]
        for name in used:
            lists.setdefault(name, []).append(photo.as_posix())
    if "train_dhaka_ai" in lists:
        lists["train_dhaka_ai_repeated"] = repeat_to(lists["train_dhaka_ai"], len(lists["train_both"]))
    for name, paths in lists.items():
        (out / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    names = dict(enumerate((prepared / "classes.txt").read_text().split()))

    def write_yaml(name: str, train: str, val: str) -> None:
        data = {"path": out.as_posix(), "train": f"{train}.txt", "val": f"{val}.txt", "names": names}
        (out / f"{name}.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    write_yaml("both", "train_both", "val_dhaka_ai")
    write_yaml("dhaka_ai_only", "train_dhaka_ai_repeated", "val_dhaka_ai")
    for name in lists:
        if not name.startswith("train"):
            write_yaml(f"eval_{name}", "train_both", name)

    counts = {name: len(paths) for name, paths in sorted(lists.items())}
    counts["distill"] = sum(row.split == "train" for row in rows)
    counts["photo_size"] = size
    done.write_text(json.dumps(counts, indent=2))
    return counts
