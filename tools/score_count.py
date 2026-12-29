"""Score every tracker's line counts against the answers of the count-check page. Later answer files win."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bdtraffic.count import check_counts, found_by_type

FOLDER = Path(__file__).parents[1] / "data/clips/count_check"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs="+")
    parser.add_argument("--clips", nargs="+", help="only these clips")
    parser.add_argument("--out", type=Path, help="CSV file for the table per clip")
    args = parser.parse_args()
    seen = json.loads((FOLDER / "candidates.json").read_text())
    answers = {"answers": {}, "types": {}, "same_as": {}}
    for file in args.answers:
        given = json.loads(file.read_text(encoding="utf-8"))
        if any(n for kinds in given.get("extra", {}).values() for n in kinds.values()):
            raise SystemExit(
                f"{file} has vehicles that were added by hand. Add them to configs/count_check.yaml first."
            )
        for part in answers:
            answers[part].update(given.get(part, {}))
    clips = args.clips or list(dict.fromkeys(s["clip"] for s in seen))
    tables = {c: check_counts([s for s in seen if s["clip"] == c], answers) for c in clips}
    table = pd.concat(tables, names=["clip"])
    whole = table.groupby("tracker").sum()
    whole["found"] = whole["right"] / whole["vehicles"]
    whole["correct"] = whole["right"] / whole["counted"]
    print(table.xs("bytetrack", level="tracker").to_string(), "\n")
    print(whole.sort_values(["right", "extra"], ascending=[False, True]).round(3).to_string())
    best = whole.drop(index="draft").sort_values(["right", "extra"], ascending=[False, True]).index[0]
    print("\n" + best + "\n" + found_by_type([s for s in seen if s["clip"] in clips], answers, best).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out)


if __name__ == "__main__":
    main()
