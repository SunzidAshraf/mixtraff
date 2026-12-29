import json
import sys
import time

import pytest

from bdtraffic import runs

# Writes a numbered checkpoint every 0.4 s
WORKER = """
import pathlib, sys, time
path, total = pathlib.Path(sys.argv[1]), int(sys.argv[2])
start = int(path.read_text()) if path.exists() else 0
for i in range(start, total):
    time.sleep(0.4)
    path.write_text(str(i + 1))
"""


def command(path, total):
    return [sys.executable, "-c", WORKER, str(path), str(total)]


def test_finishes_without_a_deadline(tmp_path):
    assert runs.run_until(command(tmp_path / "c", 3), tmp_path / "c", None, poll=0.1)
    assert (tmp_path / "c").read_text() == "3"


def test_stops_before_the_deadline_and_resumes(tmp_path):
    deadline = time.time() + 4
    assert not runs.run_until(command(tmp_path / "c", 1000), tmp_path / "c", deadline, poll=0.05, settle=0.1)
    assert time.time() < deadline + 2
    reached = int((tmp_path / "c").read_text())
    assert reached >= 2
    time.sleep(1)
    assert int((tmp_path / "c").read_text()) == reached  # the process is really gone
    assert runs.run_until(command(tmp_path / "c", reached + 2), tmp_path / "c", None, poll=0.1)


def test_a_failed_command_raises(tmp_path):
    with pytest.raises(runs.subprocess.CalledProcessError):
        runs.run_until([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "c", None, poll=0.05)


def make_run(folder, seconds, done=False, kind="train"):
    for path in (folder / runs.CHECKPOINTS[kind], folder / runs.RESULTS[kind]):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(seconds))
    (folder / "config.json").write_text(json.dumps({"kind": kind}))
    (folder / "time.json").write_text(json.dumps({"seconds": seconds}))
    if done:
        (folder / "done.json").write_text("{}")


def test_restore_takes_the_furthest_run(tmp_path):
    make_run(tmp_path / "in" / "v1" / "runs" / "coco", 10)
    make_run(tmp_path / "in" / "v2" / "runs" / "coco", 90)
    runs.restore("coco", tmp_path / "runs", tmp_path / "in")
    assert (tmp_path / "runs" / "coco" / "weights" / "last.pt").read_text() == "90"


def test_restore_prefers_a_finished_run(tmp_path):
    make_run(tmp_path / "in" / "v1" / "runs" / "coco", 10, done=True)
    make_run(tmp_path / "in" / "v2" / "runs" / "coco", 90)
    assert runs.output_of("coco", tmp_path / "runs", tmp_path / "in").read_text() == "10"


def test_unfinished_weights_are_refused(tmp_path):
    make_run(tmp_path / "runs" / "distill_coco", 10, kind="distill")
    with pytest.raises(FileNotFoundError, match="isn't finished"):
        runs.output_of("distill_coco", tmp_path / "runs")


def test_changed_settings_are_refused(tmp_path):
    make_run(tmp_path / "runs" / "coco", 10)
    with pytest.raises(ValueError, match="settings changed"):
        runs.execute("coco", {"kind": "train", "weights": "yolo26s.pt"}, tmp_path, tmp_path / "runs")
