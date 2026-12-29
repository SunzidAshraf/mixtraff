"""Turn tracks into draft labels that CVAT can import, to be corrected by hand into ground truth."""

import zipfile
from pathlib import Path

import pandas as pd

from . import CLASSES
from .count import vehicle_types


def draft(tracks: pd.DataFrame, out: Path, shortest: int = 5) -> int:
    """Write a CVAT "MOT 1.1" archive and return its number of tracks.

    Tracks seen in fewer than `shortest` frames are left out, because most are false alarms.
    """
    long = tracks.groupby("id")["frame"].transform("size") >= shortest
    tracks = tracks[long].sort_values(["frame", "id"])
    kinds = tracks["id"].map(vehicle_types(tracks)).map({name: i for i, name in enumerate(CLASSES, start=1)})
    # Columns: frame, id, x, y, w, h, keep, class, visibility
    rows = tracks[["frame", "id", "x", "y", "w", "h"]].assign(keep=1, kind=kinds, visible=1)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("gt/gt.txt", rows.to_csv(header=False, index=False, float_format="%.2f", lineterminator="\n"))
        archive.writestr("gt/labels.txt", "\n".join(CLASSES) + "\n")
    return int(tracks["id"].nunique())
