"""Run distillation and training so that a Kaggle time limit never loses work.

Each run lives in `runs/<name>`. A run that reaches the deadline is stopped just after it saves a checkpoint.
The next session copies the unfinished run from the attached output and resumes it.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

CHECKPOINTS = {"distill": "checkpoints/last.ckpt", "train": "weights/last.pt"}
RESULTS = {"distill": "exported_models/exported_last.pt", "train": "weights/best.pt"}


def restore(name: str, runs: Path, earlier: Path | None) -> None:
    """Copy a run from an earlier session's output, unless it is already here."""
    if (runs / name).exists() or earlier is None:
        return
    found = [p for p in Path(earlier).glob(f"**/runs/{name}") if (p / "config.json").exists()]
    if found:  # prefer a finished run, then the one that got furthest
        best = max(found, key=lambda p: ((p / "done.json").exists(), progress(p)))
        shutil.copytree(best, runs / name)
        print(f"{name}: continuing from {best}")


def progress(run: Path) -> float:
    files = [run / checkpoint for checkpoint in CHECKPOINTS.values() if (run / checkpoint).exists()]
    seconds = json.loads((run / "time.json").read_text())["seconds"] if (run / "time.json").exists() else 0
    return seconds if files else -1


def output_of(name: str, runs: Path, earlier: Path | None = None) -> Path:
    """The weights a finished run produced."""
    restore(name, runs, earlier)
    folder = runs / name
    if not (folder / "done.json").exists():
        raise FileNotFoundError(f"The run '{name}' isn't finished, so its weights can't be used yet.")
    kind = json.loads((folder / "config.json").read_text())["kind"]
    return folder / RESULTS[kind]


def _alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
        return True
    except ProcessLookupError:
        return False


def _stop(process: subprocess.Popen) -> None:
    """Stop the process and wait until its GPU workers are gone too, so the next run finds the memory free."""
    if os.name != "posix":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
        process.wait()
        return
    for sign, patience in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
        if _alive(process.pid):
            os.killpg(process.pid, sign)
        end = time.time() + patience
        while time.time() < end:
            process.poll()  # collects the process once it has ended
            if not _alive(process.pid):
                return
            time.sleep(0.2)


def run_until(
    command: list[str], checkpoint: Path, deadline: float | None, poll: float = 5, settle: float = 10
) -> bool:
    """Run a command. Return True if it finished, or False if the deadline came first.

    It is stopped right after a checkpoint if the next one would come too late.
    """
    environment = os.environ | {"LIGHTLY_TRAIN_EVENTS_DISABLED": "1"}  # no usage reports
    process = subprocess.Popen(command, start_new_session=os.name == "posix", env=environment)
    saves: list[float] = [checkpoint.stat().st_mtime] if checkpoint.exists() else []
    first = len(saves)
    try:
        while process.poll() is None:
            time.sleep(poll)
            if checkpoint.exists() and (not saves or checkpoint.stat().st_mtime != saves[-1]):
                saves.append(checkpoint.stat().st_mtime)
            if deadline is None or len(saves) == first:
                if deadline is not None and time.time() > deadline:
                    break  # nothing new was saved in time
                continue
            gaps = [b - a for a, b in zip(saves[first:], saves[first + 1 :], strict=False)]
            next_save = saves[-1] + 1.3 * max(gaps[-3:], default=0)
            if (next_save > deadline or time.time() > deadline) and time.time() - saves[-1] > settle:
                break  # the last checkpoint is complete, and there's no time for another
        else:
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
            return True
        return False
    finally:
        if process.poll() is None:
            _stop(process)


def packages() -> dict[str, str]:
    found = {"python": sys.version.split()[0]}
    for name in ("torch", "ultralytics", "lightly-train"):
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def execute(
    name: str,
    config: dict,
    data: Path,
    runs: Path,
    earlier: Path | None = None,
    deadline: float | None = None,
    devices: list[int] | None = None,
) -> bool:
    """Start, resume or skip one run. Return True when it is finished."""
    data, runs = Path(data).absolute(), Path(runs).absolute()
    runs.mkdir(parents=True, exist_ok=True)
    restore(name, runs, earlier)
    folder = runs / name
    if (folder / "done.json").exists():
        print(f"{name}: already finished")
        return True

    kind = config["kind"]
    job = {**config, "name": name, "data_folder": str(data), "folder": str(folder), "devices": devices or []}
    if str(config.get("weights", "")).startswith("run:"):
        job["weights"] = str(output_of(config["weights"][4:], runs, earlier))
    saved = folder / "config.json"
    if saved.exists() and json.loads(saved.read_text()) != job:
        raise ValueError(f"{name}: the settings changed since this run started. Use a new name or remove {folder}.")
    folder.mkdir(exist_ok=True)
    saved.write_text(json.dumps(job, indent=2))

    checkpoint = folder / CHECKPOINTS[kind]
    timer = folder / "time.json"
    earlier_seconds = json.loads(timer.read_text())["seconds"] if timer.exists() else 0
    print(f"{name}: {'resuming' if checkpoint.exists() else 'starting'}", flush=True)
    start = time.time()
    try:
        finished = run_until([sys.executable, "-m", f"bdtraffic.{kind}", str(saved)], checkpoint, deadline)
    finally:
        timer.write_text(json.dumps({"seconds": round(earlier_seconds + time.time() - start)}))
    hours = json.loads(timer.read_text())["seconds"] / 3600
    if not finished:
        print(f"{name}: stopped at the time limit after {hours:.2f} hours in total. Run it again to continue.")
        return False
    if not (folder / RESULTS[kind]).exists():
        raise FileNotFoundError(f"{name} ended without writing {folder / RESULTS[kind]}")
    (folder / "done.json").write_text(json.dumps({"hours": round(hours, 3), "packages": packages()}, indent=2))
    print(f"{name}: finished in {hours:.2f} hours")
    return True
