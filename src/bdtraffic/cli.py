"""The `bdtraffic` command."""

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

from . import config


def point(text: str) -> tuple[float, float]:
    x, y = text.split(",")
    return float(x), float(y)


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(
        prog="bdtraffic", description="Detect, track and count vehicles in Bangladeshi traffic."
    )
    commands = main.add_subparsers(dest="command", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        return commands.add_parser(name, help=text, description=text)

    p = add("data", "Build the YOLO dataset from the prepared labels and the original photos.")
    p.add_argument("--prepared", type=Path, required=True, help="folder with images.csv, classes.txt and labels/")
    p.add_argument("--source", type=Path, required=True, help="folder that holds both original datasets")
    p.add_argument("--data", type=Path, required=True, help="folder to create")
    p.add_argument("--size", type=int, default=960, help="longest side of the saved photos")
    p.add_argument("--limit", type=int, help="photos per dataset and split, for a trial run")

    p = add("improve", "Fill in missing training labels and build the improved detector's dataset.")
    p.add_argument("--weights", type=Path, required=True, help="the larger detector that finds missing labels")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="folder for the list of new labels and example photos")
    p.add_argument("--earlier", type=Path)

    p = add("night", "Add night versions of day photos to the improved detector's dataset. Run `improve` first.")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--number", type=int, default=2500, help="how many day photos to turn into night ones")
    p.add_argument("--out", type=Path, help="folder for a few examples")

    p = add("run", "Distil or train, in order. Finished runs are skipped and unfinished ones resume.")
    p.add_argument("names", nargs="+", help="config names, such as distill_scratch dinov3")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--earlier", type=Path, help="folder with the output of earlier sessions")
    p.add_argument("--configs", type=Path, default=Path("configs"))
    p.add_argument("--like", help="take the starting weights from this config, for `improved`")
    p.add_argument("--stop-at", type=float, help="time (Unix seconds) when the session must be finished")
    p.add_argument("--change", type=json.loads, default={}, help='JSON, such as {"train": {"epochs": 1}}, for a trial')

    p = add("evaluate", "Score finished detectors on the validation set.")
    p.add_argument("names", nargs="+")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--earlier", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--final-test", action="store_true", help="use the test set. Only once every setting is fixed")

    p = add("plots", "Draw the charts that compare the detectors.")
    p.add_argument("--results", type=Path, default=Path("results"), help="output folder of `bdtraffic evaluate`")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("plots"))
    p.add_argument("--final-test", action="store_true")

    p = add("blur", "Hide faces and number plates in a clip. Do this before uploading it anywhere.")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--weights", type=Path, required=True, help="our own detector, which finds more plates than a COCO model"
    )
    p.add_argument("--by-hand", type=Path, help="a CSV of areas that were missed: first, last, x1, y1, x2, y2")
    p.add_argument("--config", default="blur")
    p.add_argument("--configs", type=Path, default=Path("configs"))

    p = add("track", "Run all trackers on a video.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", default="tracking")
    p.add_argument("--configs", type=Path, default=Path("configs"))
    p.add_argument("--extra", action="store_true", help="also run the version 2 variants")

    p = add("draft", "Turn a tracker's results into draft labels for CVAT.")
    p.add_argument("--tracks", type=Path, required=True, help="a tracker's .csv file")
    p.add_argument("--out", type=Path, required=True, help="the .zip file to write")

    p = add("score", "Score saved tracks against the hand-corrected ones.")
    p.add_argument("--truth", type=Path, required=True, help="a CVAT MOT 1.1 export: the .zip or its gt.txt")
    p.add_argument("--tracks", type=Path, required=True, help="output folder of `bdtraffic track`")
    p.add_argument("--video", type=Path, required=True)

    p = add("count", "Count vehicles by type that cross a line.")
    p.add_argument("--tracks", type=Path, required=True, help="a tracker's .csv file")
    p.add_argument("--line", type=point, nargs=2, required=True, metavar="X,Y", help="the line's two ends, in pixels")
    p.add_argument("--by-hand", type=json.loads, help='JSON, such as {"bus": 12, "cng": 40}')

    p = add("draw", "Draw a tracker's results and the running count on the video.")
    p.add_argument("--tracks", type=Path, required=True, help="a tracker's .csv file")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--line", type=point, nargs=2, required=True, metavar="X,Y")
    p.add_argument("--out", type=Path, required=True, help="the .mp4 file to write")

    p = add("demo", "Track one clip and count the vehicles that cross a level line, in one go.")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="folder for tracked.mp4 and counts.csv")
    p.add_argument("--weights", type=Path, default=Path("weights/improved.pt"))
    p.add_argument("--tracker", default="botsort")
    p.add_argument("--line-height", type=float, default=60, help="the counting line, %% from the top")

    p = add("export", "Export a detector to ONNX and compare it with the original.")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--photos", type=Path, required=True, help="a list of photos, such as val_dhaka_ai.txt")
    p.add_argument("--out", type=Path, required=True)
    return main


def gpus() -> list[int]:
    import torch

    return list(range(torch.cuda.device_count()))


def video_info(path: Path) -> tuple[int, tuple[int, int], float]:
    import cv2

    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise SystemExit(f"Can't open {path}")
    size = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = video.get(cv2.CAP_PROP_FPS)
    frames = 0
    while video.grab():  # the count in the file's header can be wrong
        frames += 1
    video.release()
    return frames, size, fps


def main(arguments: list[str] | None = None) -> None:
    a = parser().parse_args(arguments)
    if a.command not in ("data", "count", "draft", "draw", "plots", "score"):
        from ultralytics import settings as ultralytics_settings

        ultralytics_settings.update(sync=False)  # no usage reports
    pd.set_option("display.width", 200, "display.max_columns", 50, "display.precision", 3)

    if a.command == "data":
        from .dataset import build

        start = time.time()
        print(build(a.prepared, a.source, a.data, a.size, limit=a.limit))
        print(f"Dataset ready in {time.time() - start:.0f} s")

    elif a.command == "improve":
        from .improve import prepare

        print(json.dumps(prepare(a.weights, a.data, a.out, a.earlier, 0 if gpus() else "cpu"), indent=2))

    elif a.command == "night":
        from .night import build

        print(json.dumps(build(a.data, a.number, a.out), indent=2))

    elif a.command == "run":
        from .runs import execute

        for name in a.names:
            settings = config.load(name, a.configs)
            changes = {k: v for k, v in a.change.items() if k == settings["kind"]}
            settings = config.merge(settings, changes)
            if a.like:
                settings["weights"] = config.load(a.like, a.configs)["weights"]
            if settings["kind"] == "train" and not settings["weights"]:
                raise SystemExit(f"{name} needs --like, such as --like coco")
            if not execute(name, settings, a.data, a.runs, a.earlier, a.stop_at, gpus()):
                sys.exit(0)  # the rest needs the next session

    elif a.command == "evaluate":
        from .evaluate import choose, evaluate, table
        from .runs import output_of

        split = "test" if a.final_test else "val"
        for name in a.names:
            evaluate(output_of(name, a.runs, a.earlier), name, a.data, a.out, split, device=0 if gpus() else "cpu")
        scores = table(a.out, split)
        scores.to_csv(a.out / f"{split}.csv", index=False)
        shown = ["detector", "part", "photos", "map50", "map", "target_map", "target_recall", "target_precision"]
        print(scores[shown].to_string())
        if split == "val":
            print("Best on Dhaka-AI validation:", choose(a.out))

    elif a.command == "plots":
        from . import plots

        a.out.mkdir(parents=True, exist_ok=True)
        split = "test" if a.final_test else "val"
        print(plots.compare(a.results, split, a.out / f"{split}_detectors.png"))
        print(plots.by_class(a.results, split, a.out / f"{split}_classes.png"))
        print(plots.learning(a.runs, a.out / "learning.png"))

    elif a.command == "blur":
        from .blur import blur

        settings = config.load(a.config, a.configs)
        print(json.dumps(blur(a.video, a.out, settings, a.weights, a.by_hand, 0 if gpus() else "cpu"), indent=2))
        print("Look through the clip before you upload it. Areas that were missed can be added with --by-hand.")

    elif a.command == "track":
        from .track import run_all

        settings = config.load(a.config, a.configs)
        print(run_all(a.weights, a.video, settings, a.out, 0 if gpus() else "cpu", a.extra).to_string())

    elif a.command == "draft":
        from .draft import draft

        print(f"{a.out}: {draft(pd.read_csv(a.tracks), a.out)} tracks")

    elif a.command == "score":
        from .score import score

        frames, size, fps = video_info(a.video)
        files = {path.stem: path for path in sorted(a.tracks.glob("*.txt"))}
        scores = score(a.truth, files, frames, size, fps)
        speed = a.tracks / "speed.json"
        if speed.exists():
            scores = scores.merge(pd.read_json(speed)[["tracker", "fps"]], how="left")
        scores.to_csv(a.tracks / "scores.csv", index=False)
        print(scores.to_string())

    elif a.command == "count":
        from .count import report

        print(report(pd.read_csv(a.tracks), *a.line, a.by_hand).to_string())

    elif a.command == "draw":
        from .draw import draw

        print(draw(a.video, pd.read_csv(a.tracks), a.out, tuple(a.line)))

    elif a.command == "demo":
        from .demo import process

        try:
            path, counts = process(a.video, a.out, a.weights, a.tracker, a.line_height, device=0 if gpus() else "cpu")
        except ValueError as problem:
            raise SystemExit(str(problem)) from problem
        print(counts.to_string(index=False))
        print(path)

    elif a.command == "export":
        from .export import export

        photos = [Path(p) for p in a.photos.read_text(encoding="utf-8").split("\n") if p]
        print(json.dumps(export(a.weights, photos[:: max(1, len(photos) // 50)][:50], a.out), indent=2))


if __name__ == "__main__":
    main()
