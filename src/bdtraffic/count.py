"""Count vehicles by type: once per ID when it crosses a line, and as the total of unique IDs."""

import numpy as np
import pandas as pd

from . import TARGETS

Point = tuple[float, float]


def _side(p: Point, a: Point, b: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crosses(p: Point, q: Point, a: Point, b: Point) -> int:
    """Whether the step p to q crosses the line segment a to b: +1, -1 for the other way, or 0.

    A point exactly on the line counts as the positive side, so a vehicle that stops on it is never counted twice.
    """
    before, after = _side(p, a, b) >= 0, _side(q, a, b) >= 0
    if before == after or (_side(a, p, q) >= 0) == (_side(b, p, q) >= 0):
        return 0
    return 1 if after else -1


def vehicle_types(tracks: pd.DataFrame) -> pd.Series:
    """One type per ID: the one with the most total confidence over the track."""
    votes = tracks.groupby(["id", "type"])["conf"].sum().reset_index()
    return votes.sort_values("conf", kind="stable").drop_duplicates("id", keep="last").set_index("id")["type"]


def crossings(tracks: pd.DataFrame, a: Point, b: Point) -> pd.DataFrame:
    """The first crossing of each ID. Positions are the middle of the box's lower edge, where wheels meet the road."""
    rows = []
    for i, track in tracks.sort_values("frame").groupby("id"):
        points = list(zip(track["x"] + track["w"] / 2, track["y"] + track["h"], strict=True))
        for frame, p, q in zip(track["frame"].iloc[1:], points, points[1:], strict=False):
            way = crosses(p, q, a, b)
            if way:
                rows.append((i, frame, way))
                break
    found = pd.DataFrame(rows, columns=["id", "frame", "way"])
    return found.assign(type=found["id"].map(vehicle_types(tracks)))


def by_type(types: pd.Series) -> dict[str, int]:
    """Counts for the five target types, with the rest as "other"."""
    names = types.where(types.isin(TARGETS), "other")
    return {name: int((names == name).sum()) for name in (*TARGETS, "other")}


def report(tracks: pd.DataFrame, a: Point, b: Point, by_hand: dict[str, int] | None = None) -> pd.DataFrame:
    """Both counts by type and in total, next to the hand count when there is one."""
    counts = {"line": by_type(crossings(tracks, a, b)["type"]), "unique_ids": by_type(vehicle_types(tracks))}
    if by_hand is not None:
        unknown = set(by_hand) - {*TARGETS, "other"}
        if unknown:
            raise ValueError(f"Unknown vehicle types in the hand count: {', '.join(sorted(unknown))}")
        counts["by_hand"] = {name: by_hand.get(name, 0) for name in (*TARGETS, "other")}
    out = pd.DataFrame(counts)
    out.loc["total"] = out.sum()
    if by_hand is not None:
        out["line_error"] = out["line"] - out["by_hand"]
        out["unique_ids_error"] = out["unique_ids"] - out["by_hand"]
    return out


def _vehicles(seen: list[dict], answers: dict) -> tuple[dict, list]:
    """The (tracker, type) counts of each vehicle that crossed, with repeats joined, and the counts of anything else."""
    given, same = answers["answers"], answers.get("same_as", {})
    vehicles, wrong = {}, []
    for s in seen:
        name, answer = s["name"], given.get(s["name"])
        first = same.get(name) if answer == "same" else name if answer == "crossed" else None
        while first is not None and given.get(first) == "same":
            first = same.get(first)
        if answer is None or answer == "unsure":
            continue  # left out, for the trackers too
        if first is not None and given.get(first) == "crossed":
            vehicles.setdefault(first, []).extend(s["counted_by"])
        else:
            wrong.extend(s["counted_by"])
    return vehicles, wrong


def check_counts(seen: list[dict], answers: dict) -> pd.DataFrame:
    """Each tracker's line counts against a check by eye: right, extra and missed vehicles, and how many types agree.

    `seen` has a name and counted_by, pairs of tracker and type, for every possible crossing. A vehicle that was offered
    under several names is one vehicle: `same_as` in the answers joins them, and a second count of it is an extra one.
    """
    vehicles, wrong = _vehicles(seen, answers)
    rows = []
    for tracker in sorted({t for s in seen for t, _ in s["counted_by"]}):
        counted = {v: [kind for t, kind in by if t == tracker] for v, by in vehicles.items()}
        right = [v for v, kinds in counted.items() if kinds]
        agree = sum(answers["types"][v] in {k if k in TARGETS else "other" for k in counted[v]} for v in right)
        more = sum(t == tracker for t, _ in wrong) + sum(len(kinds) - 1 for kinds in counted.values() if kinds)
        rows.append((tracker, len(vehicles), len(right) + more, len(right), more, len(vehicles) - len(right), agree))
    names = ["tracker", "vehicles", "counted", "right", "extra", "missed", "right_type"]
    return pd.DataFrame(rows, columns=names).set_index("tracker")


def found_by_type(seen: list[dict], answers: dict, tracker: str) -> pd.DataFrame:
    """How many vehicles of each type crossed, and how many of them the tracker counted, whatever type it gave."""
    vehicles, _ = _vehicles(seen, answers)
    kinds = pd.Series({v: answers["types"][v] for v in vehicles}, dtype=object)
    found = pd.Series({v: any(t == tracker for t, _ in by) for v, by in vehicles.items()}, dtype=bool)
    out = pd.DataFrame({"vehicles": kinds.value_counts(), "found": found.groupby(kinds).sum()})
    return out.reindex([*TARGETS, "other"]).fillna(0).astype(int)


APART = 18, 110  # a count belongs to a checked crossing at most this many frames and pixels away
SAME = 20  # ... or at any time, if the counted track is this close (pixels) to the crossing at the checked moment


def match_crossings(tracks: pd.DataFrame, checked: pd.DataFrame, a: Point, b: Point) -> pd.DataFrame:
    """Pair a tracker's line counts with crossings checked by eye, each at most once, with the least total distance.

    A vehicle that creeps over the line in a jam can be counted long before or after the checked moment, so a count also
    fits when its track stands on the checked spot at that moment.

    `checked` has frame, along (pixels from `a` on the line) and type. The result has one row per pair, plus rows with
    only `checked` (missed) or only `id` (extra).
    """
    from scipy.optimize import linear_sum_assignment

    found = crossings(tracks, a, b).astype({"id": int, "frame": int})  # without counts the columns have no type
    at = found[["id", "frame"]].merge(tracks, on=["id", "frame"], how="left")
    a, b = np.array(a, float), np.array(b, float)
    feet = np.stack([at["x"] + at["w"] / 2, at["y"] + at["h"]], 1).reshape(-1, 2)
    found["along"] = (feet - a) @ (b - a) / np.linalg.norm(b - a)
    late = np.abs(np.subtract.outer(checked["frame"].to_numpy(), found["frame"].to_numpy()))
    far = np.abs(np.subtract.outer(checked["along"].to_numpy(), found["along"].to_numpy()))
    cost = np.where((late <= APART[0]) & (far <= APART[1]), late * 3 + far, 1e6)
    for i, (frame, along) in enumerate(zip(checked["frame"], checked["along"], strict=True)):
        now = found[["id"]].merge(tracks[tracks["frame"] == frame], on="id", how="left")
        spot = a + (b - a) / np.linalg.norm(b - a) * along
        off = np.hypot(now["x"] + now["w"] / 2 - spot[0], now["y"] + now["h"] - spot[1]).to_numpy()
        cost[i] = np.where(off <= SAME, np.minimum(cost[i], off), cost[i])
    pairs = [(i, j) for i, j in zip(*linear_sum_assignment(cost), strict=True) if cost[i, j] < 1e6]
    rows = [(i, j) for i, j in pairs]
    rows += [(i, None) for i in range(len(checked)) if i not in {i for i, _ in pairs}]
    rows += [(None, j) for j in range(len(found)) if j not in {j for _, j in pairs}]
    out = []
    for i, j in rows:
        here = found.iloc[j] if j is not None else None
        real = checked.iloc[i] if i is not None else None
        place = real if real is not None else here
        kind = None if here is None else here["type"] if here["type"] in TARGETS else "other"
        out.append(
            {
                "checked": i,
                "id": None if here is None else here["id"],
                "frame": int(place["frame"]),
                "along": round(float(place["along"])),
                "type": None if real is None else real["type"],
                "given_type": kind,
            }
        )
    return pd.DataFrame(out, columns=["checked", "id", "frame", "along", "type", "given_type"])
