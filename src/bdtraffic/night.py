"""Night versions of day photos, because few training photos were taken at night.

The photo gets darker, with street lights, head and tail lights on the labelled vehicles, noise and a little blur. The
labels stay true, since nothing moves. It is a rough imitation, so it only adds to the real night photos.
"""

import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import CLASSES
from .improve import read_list

HEAD, TAIL, STREET = (225, 245, 255), (40, 30, 255), (120, 190, 255)  # blue, green, red
ONE_LIGHT = ("motorbike", "bicycle")
NO_LIGHT = ("rickshaw", "bicycle", "other")  # mostly without lamps


def glow(light: np.ndarray, x: float, y: float, radius: float, colour, strength: float) -> None:
    """Add a lamp: a small bright core and a wide, faint halo."""
    reach = int(radius * 5) + 1
    x1, x2 = max(0, int(x) - reach), min(light.shape[1], int(x) + reach + 1)
    y1, y2 = max(0, int(y) - reach), min(light.shape[0], int(y) + reach + 1)
    if x1 >= x2 or y1 >= y2:
        return
    yy, xx = np.mgrid[y1:y2, x1:x2]
    far = ((xx - x) ** 2 + (yy - y) ** 2) / max(radius, 0.5) ** 2
    shape = np.exp(-far) + 0.18 * np.exp(-far / 8)
    light[y1:y2, x1:x2] += shape[..., None] * np.array(colour, np.float32) * strength


def to_night(photo: np.ndarray, vehicles: list[tuple[str, float, float, float, float]], seed: int) -> np.ndarray:
    """`vehicles` holds a type and the box in pixels: left, top, width and height."""
    random = np.random.default_rng(seed)
    height, width = photo.shape[:2]
    # Bright areas such as the sky lose the most, and colours fade
    image = (photo / 255.0).astype(np.float32) ** random.uniform(1.2, 1.8)
    grey = image.mean(2, keepdims=True)
    image = (grey + (image - grey) * random.uniform(0.35, 0.8)) * random.uniform(0.28, 0.9)
    image *= np.linspace(random.uniform(0.2, 0.7), 1, height, dtype=np.float32)[:, None, None]
    image *= np.array([random.uniform(0.8, 1.15), 1, random.uniform(0.9, 1.25)], np.float32)

    light = np.zeros_like(image)
    for _ in range(random.integers(0, 5)):
        place = random.uniform(0, width), random.uniform(0, height * 0.35)
        glow(light, *place, random.uniform(0.006, 0.03) * width, STREET, random.uniform(0.002, 0.005))
    towards = random.random()  # traffic in one photo mostly faces the same way
    for kind, x, y, w, h in vehicles:
        if random.random() < (0.85 if kind in NO_LIGHT else 0.15):
            continue
        front = random.random() < towards
        colour, strength = (HEAD, random.uniform(0.004, 0.009)) if front else (TAIL, random.uniform(0.0025, 0.006))
        radius = min(w, h) * random.uniform(0.03, 0.08) * (1.4 if front else 1)
        row = y + h * random.uniform(0.55, 0.75)
        for side in (0.5,) if kind in ONE_LIGHT else (0.2, 0.8):
            glow(light, x + w * side, row, radius, colour, strength)
    image += light

    if random.random() < 0.4:
        image = cv2.GaussianBlur(image, (0, 0), random.uniform(0.4, 1.2))
    image += random.normal(0, random.uniform(0.004, 0.025), image.shape).astype(np.float32)
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def convert(photo: str, seed: int) -> str:
    """Save a night version next to a training photo of the improved set, with a copy of its labels."""
    source = Path(photo)
    label = source.parents[1] / "labels" / f"{source.stem}.txt"
    image = cv2.imread(photo)
    height, width = image.shape[:2]
    vehicles = []
    for line in label.read_text().splitlines():
        kind, *box = line.split()
        x, y, w, h = map(float, box)
        vehicles.append((CLASSES[int(kind)], (x - w / 2) * width, (y - h / 2) * height, w * width, h * height))
    new = source.with_name(f"{source.stem}_as_night.jpg")
    cv2.imwrite(str(new), to_night(image, vehicles, seed), [cv2.IMWRITE_JPEG_QUALITY, 90])
    shutil.copyfile(label, label.with_name(f"{new.stem}.txt"))
    return new.as_posix()


def build(data: Path, number: int, out: Path | None = None, seed: int = 42) -> dict[str, int]:
    """Add night versions of day photos to the improved training set and write night.yaml. Run `improve` first."""
    data = Path(data).absolute()
    listed = read_list(data / "train_improved.txt")
    real = {Path(p).name for p in read_list(data / "train_night.txt")}
    day = sorted({p for p in listed if Path(p).name not in real})
    chosen = np.random.default_rng(seed).permutation(len(day))[:number]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        new = list(pool.map(convert, [day[i] for i in chosen], range(seed, seed + len(chosen)), chunksize=8))
    (data / "train_with_night.txt").write_text("\n".join(listed + new) + "\n", encoding="utf-8")
    settings = yaml.safe_load((data / "improved.yaml").read_text(encoding="utf-8")) | {"train": "train_with_night.txt"}
    (data / "night.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(new[:: max(1, len(new) // 12)][:12]):
            shutil.copyfile(path, Path(out) / f"as_night_{i:02}.jpg")
    return {"real_night_photos": len(real), "night_versions": len(new), "listed": len(listed) + len(new)}
