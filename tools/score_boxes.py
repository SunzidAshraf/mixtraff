"""Score all trackers with HOTA, IDF1 and MOTA against the boxes checked on the box-check page.

    python tools/score_boxes.py checked_boxes.json --tracks data/clips/tracking_original --out results/tracking.csv

Only the seconds and the part of the road in configs/truth.yaml are scored.
"""

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from bdtraffic.score import score, score_clips
from bdtraffic.truth import BOX, cut_to_zone, read_checked


def write(rows: pd.DataFrame, first: int, path: Path) -> Path:
    rows = rows[["frame", "id", *BOX]].assign(frame=rows["frame"] - first + 1, keep=1, kind=1, visible=1)
    rows.to_csv(path, header=False, index=False)
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checked", type=Path)
    p.add_argument("--tracks", type=Path, required=True, help="a folder for each clip with a .csv for each tracker")
    p.add_argument("--zones", type=Path, default=Path("configs/truth.yaml"))
    p.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    checked = json.loads(a.checked.read_text(encoding="utf-8"))["clips"]
    zones = yaml.safe_load(a.zones.read_text(encoding="utf-8"))
    tables = []
    with tempfile.TemporaryDirectory() as folder:
        clips = {}
        for clip, answers in checked.items():
            if not answers["watched"]:
                print(f"Note: {clip} was not watched for missed vehicles.")
            (first, last), zone = zones[clip]["frames"], zones[clip]["zone"]
            work = Path(folder) / clip
            work.mkdir()
            truth, files = read_checked(answers["vehicles"], tuple(a.size)), {}
            truth = truth[truth["frame"].between(first, last)]
            for path in sorted((a.tracks / clip).glob("*.csv")):
                tracks = pd.read_csv(path)
                kept, scored = cut_to_zone(truth, tracks[tracks["frame"].between(first, last)], zone)
                files[path.stem] = write(scored, first, work / f"{path.stem}.txt")
            clips[clip] = (write(kept, first, work / "truth"), files, last - first + 1)
            print(f"{clip}: {kept['id'].nunique()} vehicles, {len(kept)} boxes")
            tables.append(score(*clips[clip], a.size).assign(clip=clip))
        tables.insert(0, score_clips(clips, a.size).assign(clip="all"))
    table = pd.concat(tables, ignore_index=True)
    table = table[["clip", *table.columns.drop("clip")]]
    print(table.to_string(index=False, float_format="%.1f"))
    if a.out:
        table.to_csv(a.out, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
