"""Score tracks against hand-corrected ground truth with TrackEval: HOTA, MOTA, IDF1 and ID switches."""

import shutil
import tempfile
import zipfile
from pathlib import Path

import pandas as pd


def read_mot(path: Path) -> pd.DataFrame:
    """Read a MOTChallenge file, or the .zip of a CVAT "MOT 1.1" export."""
    if Path(path).suffix == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open("gt/gt.txt") as file:
            return pd.read_csv(file, header=None)
    if Path(path).stat().st_size == 0:
        return pd.DataFrame(columns=range(7))
    return pd.read_csv(path, header=None)


def read_truth(truth: Path, frames: int) -> pd.DataFrame:
    """Read true tracks and refuse files that would give wrong scores."""
    gt = read_mot(truth)
    gt = gt[gt[6] != 0]  # 0 marks boxes to ignore
    if gt.empty:
        raise ValueError(f"{truth} has no boxes")
    if gt[0].min() < 1 or gt[0].max() > frames:
        raise ValueError(f"Frames in {truth} run from {gt[0].min()} to {gt[0].max()}, but the clip has 1 to {frames}")
    if gt.duplicated([0, 1]).any():
        raise ValueError(f"{truth} uses the same ID twice in one frame")
    return gt


def score(truth: Path, trackers: dict[str, Path], frames: int, size: tuple[int, int], fps: float = 30) -> pd.DataFrame:
    """Compare every tracker with the truth of one clip. All vehicle types count as one class."""
    return score_clips({"clip": (truth, trackers, frames)}, size, fps)


def score_clips(
    clips: dict[str, tuple[Path, dict[str, Path], int]], size: tuple[int, int], fps: float = 30
) -> pd.DataFrame:
    """Compare every tracker with the truth of several clips together.

    `clips` gives each clip's true tracks, its trackers' files and its number of frames.
    """
    import trackeval

    names = list(next(iter(clips.values()))[1])
    work = Path(tempfile.mkdtemp())
    try:
        for clip, (truth, trackers, frames) in clips.items():
            folder = work / "gt" / "BD-test" / clip
            (folder / "gt").mkdir(parents=True)
            # Columns: frame, id, x, y, w, h, keep, class, visibility
            rows = read_truth(truth, frames).iloc[:, :6].assign(keep=1, kind=1, visible=1)
            rows.to_csv(folder / "gt" / "gt.txt", header=False, index=False)
            (folder / "seqinfo.ini").write_text(
                f"[Sequence]\nname={clip}\nimDir=img1\nframeRate={round(fps)}\nseqLength={frames}\n"
                f"imWidth={size[0]}\nimHeight={size[1]}\nimExt=.jpg\n"
            )
            for name in names:
                folder = work / "trackers" / "BD-test" / name / "data"
                folder.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(trackers[name], folder / f"{clip}.txt")
        (work / "gt" / "seqmaps").mkdir()
        (work / "gt" / "seqmaps" / "BD-test.txt").write_text("\n".join(["name", *clips]) + "\n")

        quiet = {"PRINT_CONFIG": False}
        evaluator = trackeval.Evaluator(
            quiet
            | {"PRINT_RESULTS": False, "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False}
            | {"OUTPUT_DETAILED": False, "PLOT_CURVES": False, "BREAK_ON_ERROR": True, "LOG_ON_ERROR": None}
        )
        dataset = trackeval.datasets.MotChallenge2DBox(
            quiet
            | {"GT_FOLDER": str(work / "gt"), "TRACKERS_FOLDER": str(work / "trackers"), "BENCHMARK": "BD"}
            | {"SPLIT_TO_EVAL": "test", "TRACKERS_TO_EVAL": names, "DO_PREPROC": False}
        )
        metrics = [
            trackeval.metrics.HOTA(quiet),
            trackeval.metrics.CLEAR(quiet),
            trackeval.metrics.Identity(quiet),
        ]
        results = evaluator.evaluate([dataset], metrics)[0]["MotChallenge2DBox"]
        rows = []
        for name in names:
            r = results[name]["COMBINED_SEQ"]["pedestrian"]  # the only class name this TrackEval dataset has
            rows.append(
                {"tracker": name}
                | {k: 100 * r["HOTA"][k].mean() for k in ("HOTA", "DetA", "AssA")}
                | {"MOTA": 100 * r["CLEAR"]["MOTA"], "IDF1": 100 * r["Identity"]["IDF1"]}
                | {"id_switches": int(r["CLEAR"]["IDSW"]), "ids": int(r["Count"]["IDs"])}
                | {"true_ids": int(r["Count"]["GT_IDs"])}
            )
        return pd.DataFrame(rows).sort_values("HOTA", ascending=False, ignore_index=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
