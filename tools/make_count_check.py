"""Make a page for counting by hand: one short moving picture for each vehicle that may have crossed the line.

It gathers the crossings of every tracker and of the draft labels, also of vehicles that were found shortly after or
before the line, and the ones added by eye in configs/count_check.yaml. The page doesn't say what the program counted.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from bdtraffic import TARGETS
from bdtraffic.count import crosses, crossings, vehicle_types

ROOT = Path(__file__).parents[1]
CARRY_ON = 25  # frames a track is carried on at both ends, for vehicles found late or lost early
STEPS = range(-4, 5)  # a moving picture has nine frames, four on each side of the crossing
PACE, SLOW = 4, (8, 16, 32)  # frames between two of them, and for slow vehicles in the second look
SIZE = 320


def overlap(p, q) -> float:
    """Intersection over union of two x, y, w, h boxes."""
    w = min(p[0] + p[2], q[0] + q[2]) - max(p[0], q[0])
    h = min(p[1] + p[3], q[1] + q[3]) - max(p[1], q[1])
    return 0.0 if w <= 0 or h <= 0 else w * h / (p[2] * p[3] + q[2] * q[3] - w * h)


def longer(track: pd.DataFrame) -> tuple[dict, int, int]:
    """A box for every frame, with gaps filled and the ends carried on, and the first and last real frame."""
    track = track.sort_values("frame").drop_duplicates("frame")
    known, boxes = track["frame"].to_numpy(), track[["x", "y", "w", "h"]].to_numpy(float)
    frames = np.arange(known[0], known[-1] + 1)
    boxes = np.stack([np.interp(frames, known, boxes[:, k]) for k in range(4)], 1)
    out = {int(f): b for f, b in zip(frames, boxes, strict=True)}
    first, last, k = int(frames[0]), int(frames[-1]), min(8, len(frames) - 1)
    if k >= 4:
        before, after = (boxes[k, :2] - boxes[0, :2]) / k, (boxes[-1, :2] - boxes[-1 - k, :2]) / k
        for s in range(1, CARRY_ON + 1):
            out[first - s] = np.r_[boxes[0, :2] - before * s, boxes[0, 2:]]
            out[last + s] = np.r_[boxes[-1, :2] + after * s, boxes[-1, 2:]]
    return out, first, last


def candidates(sources: dict[str, pd.DataFrame], a, b) -> list[dict]:
    """Every possible crossing once, with the sources that counted it and those that only came near."""
    end, found = max(int(t["frame"].max()) for t in sources.values()), []
    for name, tracks in sources.items():
        types, boxes = vehicle_types(tracks), {i: longer(t) for i, t in tracks.groupby("id")}
        rows = [(int(r.frame), r.id, True) for r in crossings(tracks, a, b).itertuples()]
        counted = {i for _, i, _ in rows}
        for i, (box, first, last) in boxes.items():
            if i in counted or last - first < 8:
                continue
            feet = {f: (q[0] + q[2] / 2, q[1] + q[3]) for f, q in box.items() if 1 <= f <= end}
            near = (f for f in sorted(feet) if (f <= first or f > last) and f - 1 in feet)
            hit = next((f for f in near if crosses(feet[f - 1], feet[f], a, b)), None)
            if hit:
                rows.append((hit, i, False))
        for frame, i, sure in sorted(rows):
            box = boxes[i][0]
            for c in found:
                if c["source"] == name:
                    continue
                shared = [f for f in box if f in c["box"] and abs(f - frame) <= 25 and abs(f - c["frame"]) <= 40]
                best = sorted(overlap(box[f], c["box"][f]) for f in shared)[-5:]
                if len(best) >= 3 and np.mean(best) > 0.5:
                    c["counted_by" if sure else "near"].append([name, types[i]] if sure else name)
                    break
            else:
                new = {"frame": frame, "source": name, "track": int(i), "type": types[i], "box": box}
                found.append({**new, "counted_by": [[name, types[i]]] if sure else [], "near": [] if sure else [name]})
    return sorted(found, key=lambda c: c["frame"])


def pace(c: dict) -> int:
    """Frames between two pictures: more for a slow vehicle, until its wheels clearly move."""
    feet = {f: q[1] + q[3] for f, q in c["box"].items()}
    for step in SLOW:
        ends = [f for s in (-4, 4) if (f := c["frame"] + s * step) in feet]
        if not ends:
            return SLOW[0]
        moved = sum(abs(feet[f] - feet[c["frame"]]) for f in ends)
        if moved > 0.6 * len(ends) * c["box"][c["frame"]][3]:
            return step
    return SLOW[-1]


def pictures(clip: Path, found: list[dict], a, b, out: Path) -> None:
    """One strip of small frames for each vehicle."""
    video = cv2.VideoCapture(str(clip))
    end = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    wide, high = int(video.get(3)), int(video.get(4))
    jobs, strips = {}, {}
    for c in found:
        x, y, w, h = c["box"][c["frame"]]
        step = c.get("pace", PACE)
        around = [c["box"][c["frame"] + s] for s in (-3 * step, 3 * step) if c["frame"] + s in c["box"]] + [
            c["box"][c["frame"]]
        ]
        reach = max(
            max(abs(q[0] + q[2] / 2 - x - w / 2) + q[2] / 2, abs(q[1] + q[3] / 2 - y - h / 2) + q[3] / 2)
            for q in around
        )
        side = int(min(max(reach * 2.3, 240), 760))
        left = int(min(max(x + w / 2 - side / 2, 0), wide - side))
        top = int(min(max(y + h / 2 - side / 2, 0), high - side))
        strips[c["name"]] = [None] * len(STEPS)
        for k, s in enumerate(STEPS):
            jobs.setdefault(min(max(c["frame"] + s * step, 1), end), []).append((c, k, left, top, side))
    frame = 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        frame += 1
        if frame not in jobs:
            continue
        if "night" in clip.stem:  # brighter, only to see more
            image = (255 * (image / 255.0) ** 0.6).astype(np.uint8)
        cv2.line(image, a, b, (255, 255, 255), 2, cv2.LINE_AA)
        for c, k, left, top, side in jobs[frame]:
            crop = cv2.resize(image[top : top + side, left : left + side], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            q = c["box"].get(frame)
            if q is not None:
                p1 = (int((q[0] - left) * SIZE / side), int((q[1] - top) * SIZE / side))
                p2 = (int((q[0] + q[2] - left) * SIZE / side), int((q[1] + q[3] - top) * SIZE / side))
                cv2.rectangle(crop, p1, p2, (0, 255, 255), 1, cv2.LINE_AA)
            strips[c["name"]][k] = crop
    for name, strip in strips.items():
        last = next(s for s in reversed(strip) if s is not None)
        cv2.imwrite(
            str(out / f"{name}.jpg"),
            np.hstack([last if s is None else s for s in strip]),
            [cv2.IMWRITE_JPEG_QUALITY, 62],
        )


def one_clip(name: str, settings: dict, clips: Path, run: Path, out: Path, again: bool) -> list[dict]:
    a, b = (tuple(p) for p in settings["lines"][name])
    files = sorted((run / "tracks" / name).glob("*.csv"), key=lambda p: (p.stem != "bytetrack", p.stem))
    sources = {p.stem: pd.read_csv(p) for p in files} | {"draft": pd.read_csv(run / "drafts" / name / "botsort.csv")}
    found = candidates(sources, a, b)
    for frame, along, kind in settings["by_eye"].get(name, []):
        x, y = (a[k] + (b[k] - a[k]) * along for k in (0, 1))
        box = {frame: np.array([x - 35, y - 90, 70, 95])}
        found.append(
            {"frame": frame, "source": "by eye", "track": 0, "type": kind, "box": box, "counted_by": [], "near": []}
        )
    found.sort(key=lambda c: c["frame"])
    for k, c in enumerate(found, 1):
        c["name"] = f"{name}_{k:03d}"
    if again:
        pairs = settings["second_look"].get(name, {})
        shown = [{**c, "pace": pace(c)} for k, c in enumerate(found, 1) if k in pairs or k in pairs.values()]
        pictures(clips / f"{name}.mp4", shown, a, b, out / "second_pictures")
        same = {f"{name}_{k:03d}": other and f"{name}_{other:03d}" for k, other in pairs.items()}
        found = [{**c, "compare": same.get(c["name"]), "again": c["name"] in same} for c in found]
    else:
        pictures(clips / f"{name}.mp4", found, a, b, out / "pictures")
    return [{"clip": name, **{k: v for k, v in c.items() if k != "box"}} for c in found]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, default=ROOT / "data/clips/upload")
    parser.add_argument("--run", type=Path, default=ROOT / "data/clips/tracking_run1")
    parser.add_argument("--out", type=Path, default=ROOT / "data/clips/count_check")
    parser.add_argument("--again", action="store_true", help="only the second look, with longer footage")
    args = parser.parse_args()
    settings = yaml.safe_load((ROOT / "configs/count_check.yaml").read_text())
    names = settings["first"] + settings["later"]
    folder, file = ("second_pictures", "second_look.html") if args.again else ("pictures", "index.html")
    (args.out / folder).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(one_clip, n, settings, args.clips, args.run, args.out, args.again) for n in names]
        rows = [r for job in jobs for r in job.result()]
    if args.again:
        rows = [r for r in rows if r["again"]]
    else:
        (args.out / "candidates.json").write_text(json.dumps(rows, indent=1))
    # The page gets no hint of what the program counted
    kinds = [r["type"] if r["type"] in TARGETS else "other" for r in rows]
    if args.again:  # start from the types given the first time
        given = json.loads((args.out / "count_answers.json").read_text(encoding="utf-8"))["types"]
        kinds = [given.get(r["name"], t) for r, t in zip(rows, kinds, strict=True)]
    shown = [{k: r.get(k) for k in ("name", "clip", "compare")} | {"type": t} for r, t in zip(rows, kinds, strict=True)]
    data = {
        "items": shown,
        "first": settings["first"],
        "later": settings["later"],
        "folder": folder,
        "again": args.again,
    }
    page = (
        (Path(__file__).parent / "count_check.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(data))
    )
    (args.out / file).write_text(page, encoding="utf-8")
    print(pd.Series([r["clip"] for r in rows]).value_counts(sort=False).to_string(), "\n", args.out / file)


if __name__ == "__main__":
    main()
