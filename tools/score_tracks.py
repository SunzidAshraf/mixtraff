"""Score the line counts of every tracker against results/crossings.csv, the crossings that were checked by eye."""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from bdtraffic import TARGETS
from bdtraffic.count import match_crossings

ROOT = Path(__file__).parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, help="folder with one folder per clip, from `bdtraffic track`")
    parser.add_argument("--clips", nargs="+", help="only these clips")
    parser.add_argument("--out", type=Path, help="CSV file for the table per clip")
    parser.add_argument("--extra", action="store_true", help="list the counts without a checked crossing")
    args = parser.parse_args()
    lines = yaml.safe_load((ROOT / "configs/count_check.yaml").read_text())["lines"]
    checked = pd.read_csv(ROOT / "results/crossings.csv")
    rows, kinds = [], []
    for clip in args.clips or [p.name for p in sorted(args.tracks.iterdir()) if p.is_dir()]:
        real = checked[checked["clip"] == clip].reset_index(drop=True)
        for file in sorted((args.tracks / clip).glob("*.csv")):
            m = match_crossings(pd.read_csv(file), real, *lines[clip])
            hit, extra = m[m["checked"].notna() & m["id"].notna()], m[m["checked"].isna()]
            agree = int((hit["type"] == hit["given_type"]).sum())
            rows.append((clip, file.stem, len(real), len(hit), len(real) - len(hit), len(extra), agree))
            kinds += [(file.stem, clip, t, i in set(hit["checked"])) for i, t in enumerate(real["type"])]
            if args.extra:
                for e in extra.itertuples():
                    print(
                        f"{clip} {file.stem}: frame {e.frame}, {e.along} px along the line, {e.given_type}, ID {e.id}"
                    )
    table = pd.DataFrame(rows, columns=["clip", "tracker", "vehicles", "found", "missed", "extra", "right_type"])
    whole = table.drop(columns="clip").groupby("tracker").sum().sort_values(["found", "extra"], ascending=[False, True])
    print(whole.assign(share=(whole["found"] / whole["vehicles"]).round(3)).to_string(), "\n")
    best = whole.index[0]
    print(best, "by clip\n", table[table["tracker"] == best].drop(columns="tracker").to_string(index=False), "\n")
    kinds = pd.DataFrame(kinds, columns=["tracker", "clip", "type", "found"]).query("tracker == @best")
    print(kinds.groupby("type")["found"].agg(["size", "sum"]).reindex([*TARGETS, "other"]).to_string())
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
