"""Ground-truth tracks: drafts from two detectors, the boxes checked by eye, and the zone that is scored."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

BOX = ["x", "y", "w", "h"]


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` with every box in `b` (x, y, w, h)."""
    a, b = np.asarray(a, float).reshape(-1, 4)[:, None], np.asarray(b, float).reshape(-1, 4)[None]
    low = np.maximum(a[..., :2], b[..., :2])
    high = np.minimum(a[..., :2] + a[..., 2:], b[..., :2] + b[..., 2:])
    shared = np.clip(high - low, 0, None).prod(-1)
    return shared / (a[..., 2:].prod(-1) + b[..., 2:].prod(-1) - shared + 1e-9)


def pairs(a: np.ndarray, b: np.ndarray, least: float) -> list[tuple[int, int]]:
    """Pair boxes one to one so that the total IoU is highest. Pairs under `least` are dropped."""
    iou = overlap(a, b)
    return [(i, j) for i, j in zip(*linear_sum_assignment(-iou), strict=True) if iou[i, j] >= least]


def fuse(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    """Join two detectors' boxes: the mean where they agree, and also the boxes only one of them has."""
    second = dict(list(second.groupby("frame")))
    out = []
    for frame, a in first.groupby("frame"):
        b = second.pop(frame, None)
        a = a.reset_index(drop=True)
        if b is not None:
            b = b.reset_index(drop=True)
            same = pairs(a[BOX].to_numpy(), b[BOX].to_numpy(), 0.6)
            i, j = [p[0] for p in same], [p[1] for p in same]
            a[BOX] = a[BOX].astype(float)
            a.loc[i, BOX] = (a.loc[i, BOX].to_numpy() + b.loc[j, BOX].to_numpy()) / 2
            out.append(b.drop(index=j))
        out.append(a)
    return pd.concat([*out, *second.values()], ignore_index=True)


def join_tracks(sources: list[pd.DataFrame], together: int = 5) -> list[list[tuple[int, int]]]:
    """Group the tracks of several trackers that follow the same vehicle, as (source, id) lists.

    Two tracks belong together when their boxes overlap in at least `together` frames. Tracks of one source that are
    seen at the same time stay apart.
    """
    frames = {(s, int(i)): set(g["frame"]) for s, t in enumerate(sources) for i, g in t.groupby("id")}
    seen: Counter = Counter()
    by_frame = [dict(list(t.groupby("frame"))) for t in sources]
    for s, one in enumerate(by_frame):
        for z, other in enumerate(by_frame[s + 1 :], s + 1):
            for frame in one.keys() & other.keys():
                a, b = one[frame], other[frame]
                for i, j in pairs(a[BOX].to_numpy(), b[BOX].to_numpy(), 0.5):
                    seen[(s, int(a["id"].iloc[i])), (z, int(b["id"].iloc[j]))] += 1
    group = {track: [track] for track in frames}
    for (a, b), count in seen.most_common():
        one, other = group[a], group[b]
        clash = any(p[0] == q[0] and len(frames[p] & frames[q]) > 3 for p in one for q in other)
        if count >= together and one is not other and not clash:
            one += other
            for track in other:
                group[track] = one
    return sorted({id(g): sorted(g) for g in group.values()}.values(), key=lambda g: min(min(frames[t]) for t in g))


def draft_boxes(sources: list[pd.DataFrame], boxes: pd.DataFrame, first: int, last: int) -> list[dict]:
    """Draft one track per vehicle, with the detectors' own boxes in place of the trackers' predicted ones.

    `sources` are the results of trackers, `boxes` the detections. Frames without a detection are filled in between
    two others, never added at a track's ends.
    """
    rows = []
    for number, group in enumerate(join_tracks(sources), 1):
        for s, i in group:
            t = sources[s]
            rows.append(t[t["id"] == i].assign(vehicle=number, source=s))
    tracks = pd.concat(rows).drop_duplicates(["vehicle", "frame"], keep="last")
    found: dict[int, dict[int, np.ndarray]] = {}
    kinds: dict[int, Counter] = {}
    by_frame = dict(list(boxes.groupby("frame")))
    for frame, t in tracks.groupby("frame"):
        if frame not in by_frame:
            continue
        d = by_frame[frame]
        for i, j in pairs(t[BOX].to_numpy(), d[BOX].to_numpy(), 0.3):
            vehicle = int(t["vehicle"].iloc[i])
            found.setdefault(vehicle, {})[int(frame)] = d[BOX].iloc[j].to_numpy(float)
            kinds.setdefault(vehicle, Counter())[d["type"].iloc[j]] += d["conf"].iloc[j]
    out = []
    for vehicle, seen in sorted(found.items()):
        known = sorted(seen)
        frames = np.arange(max(first, known[0]), min(last, known[-1]) + 1)
        if len(frames) == 0:
            continue
        filled = np.stack([np.interp(frames, known, [seen[f][c] for f in known]) for c in range(4)], axis=1)
        smooth = pd.DataFrame(filled).rolling(5, center=True, min_periods=1).median().to_numpy().copy()
        # The median pulls the ends of a moving track inwards, so the ends keep their own boxes.
        smooth[:2], smooth[-2:] = filled[:2], filled[-2:]
        kind = kinds[vehicle].most_common(1)[0][0]
        real = sum(first <= f <= last for f in known)
        out.append({"type": kind, "start": int(frames[0]), "boxes": smooth.round(1).tolist(), "detected": real})
    return out


def in_zone(boxes: np.ndarray, zone: list) -> np.ndarray:
    """Whether the middle of each box's lower edge is inside the zone, a polygon of points in pixels."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    x, y = boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3]
    inside = np.zeros(len(boxes), bool)
    for (x1, y1), (x2, y2) in zip(zone, [*zone[1:], zone[0]], strict=True):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def read_checked(vehicles: list[dict], size: tuple[int, int]) -> pd.DataFrame:
    """Turn a clip's checked boxes from the box-check page into rows of frame, id, x, y, w, h and type.

    Removed vehicles are left out. Boxes marked as the same vehicle get one ID, and the kept box wins in frames that
    have both. Boxes are cut at the edges of the picture.
    """
    missing = [v["id"] for v in vehicles if not v["state"] and not v["same"]]
    if missing:
        raise ValueError(f"These vehicles are not checked yet: {missing}")
    state = {v["id"]: v["state"] for v in vehicles}
    rows = []
    for v in sorted(vehicles, key=lambda v: v["same"] is not None):
        number = v["same"] or v["id"]
        if state[number] == "good":
            kind = next(o["type"] for o in vehicles if o["id"] == number)
            rows += [(v["start"] + n, number, *b, kind) for n, b in enumerate(v["boxes"])]
    out = pd.DataFrame(rows, columns=["frame", "id", *BOX, "type"]).drop_duplicates(["frame", "id"])
    right, low = (out["x"] + out["w"]).clip(upper=size[0]), (out["y"] + out["h"]).clip(upper=size[1])
    out["x"], out["y"] = out["x"].clip(lower=0), out["y"].clip(lower=0)
    out["w"], out["h"] = right - out["x"], low - out["y"]
    return out[(out["w"] > 1) & (out["h"] > 1)].sort_values(["frame", "id"], ignore_index=True)


def cut_to_zone(truth: pd.DataFrame, tracks: pd.DataFrame, zone: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep what is scored: the true boxes in the zone, and the tracker's boxes that belong to them.

    A tracker's box that matches a true box is kept or left out together with it, so that a vehicle on the zone's
    edge is not counted as an error. Other boxes are judged by their own position.
    """
    truth, tracks = truth.reset_index(drop=True), tracks.reset_index(drop=True)
    true_in = in_zone(truth[BOX].to_numpy(), zone)
    keep = in_zone(tracks[BOX].to_numpy(), zone)
    by_frame = tracks.groupby("frame").indices
    for frame, a in truth.groupby("frame").indices.items():
        b = by_frame.get(frame, [])
        for i, j in pairs(truth.loc[a, BOX].to_numpy(), tracks.loc[b, BOX].to_numpy(), 0.5):
            keep[b[j]] = true_in[a[i]]
    return truth[true_in], tracks[keep]
