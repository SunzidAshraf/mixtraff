"""Write a Kaggle notebook that carries this package inside it, so it runs before the code is on GitHub.

python tools/make_kaggle_notebook.py data                         # CPU: shrink the photos once
python tools/make_kaggle_notebook.py trial                        # GPU: a short run of every part
python tools/make_kaggle_notebook.py train distill_scratch dinov3 # GPU: real runs, in this order
python tools/make_kaggle_notebook.py results                      # GPU: compare the finished detectors
python tools/make_kaggle_notebook.py improve                      # GPU: train a better detector after that
python tools/make_kaggle_notebook.py night                        # GPU: continue from it with more night photos
python tools/make_kaggle_notebook.py clips                        # GPU: draft labels, tracking and counts for clips
"""

import argparse
import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
PARTS = ["pyproject.toml", "README.md", "LICENSE", "src/bdtraffic/*.py", "configs/*.yaml"]

INSTALL = """
import base64, io, os, subprocess, sys, time, zipfile
from importlib.metadata import version
from pathlib import Path

START = time.time()
CODE = Path("/tmp/bdtraffic/code")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PACKAGE.replace("\\n", "")))).extractall(CODE)
os.chdir(CODE)
# Keep Kaggle's own PyTorch, which matches its GPU drivers
keep = "\\n".join(f"{name}=={version(name)}" for name in ("torch", "torchvision"))
Path("/tmp/keep.txt").write_text(keep)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/keep.txt", "-e", ".[EXTRAS]"], check=True)
print(keep)
INPUT, WORK, DATA = Path("/kaggle/input"), Path("/kaggle/working"), Path("/tmp/bdtraffic/data")


def bdtraffic(*arguments, check=True):
    subprocess.run([sys.executable, "-m", "bdtraffic.cli", *map(str, arguments)], check=check)


# For code that needs NumPy or PyTorch: this notebook may still hold the versions from before the install
def script(text, *arguments):
    subprocess.run([sys.executable, "-c", text, *map(str, arguments)], check=True)
"""

BUILD = """
import shutil
found = [p for p in INPUT.rglob("classes.txt") if (p.parent / "images.csv").exists()]
if found:
    prepared = found[0].parent
else:
    prepared = Path("/tmp/bdtraffic/prepared")
    shutil.unpack_archive(next(INPUT.rglob("prepared.zip")), prepared)
bdtraffic("data", "--prepared", prepared, "--source", INPUT, "--data", DATA, "--size", SIZE)
subprocess.run(["tar", "-cf", WORK / "data.tar", "-C", DATA.parent, "data"], check=True)
print(f"data.tar: {(WORK / 'data.tar').stat().st_size / 1e9:.1f} GB")
"""

UNPACK = """
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
DATA.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(["tar", "-xf", next(INPUT.rglob("data.tar")), "-C", DATA.parent], check=True)
print((DATA / "counts.json").read_text())
"""

TRAIN = """
# Kaggle ends a session after 12 hours and may drop its output, so stop well before that
STOP_AT = START + HOURS * 3600
bdtraffic("run", *RUNS, "--data", DATA, "--runs", WORK / "runs", "--earlier", INPUT, "--stop-at", STOP_AT)
"""

SCORE = """
finished = [n for n in RUNS if not n.startswith("distill") and (WORK / "runs" / n / "done.json").exists()]
if finished:
    bdtraffic("evaluate", *finished, "--data", DATA, "--runs", WORK / "runs", "--out", WORK / "results", check=False)
"""

TRIAL = """
import json

SHORT = json.dumps({"distill": {"epochs": 3}, "train": {"epochs": 3, "close_mosaic": 1}})
ONE = json.dumps({"distill": {"epochs": 1}, "train": {"epochs": 1, "close_mosaic": 0}})
RUNS = WORK / "runs"


def run(name, changes, minutes=None):
    start = time.time()
    stop = ["--stop-at", start + 60 * minutes] if minutes else []
    bdtraffic("run", name, "--data", DATA, "--runs", RUNS, "--change", changes, *stop)
    done = (RUNS / name / "done.json").exists()
    print(f"### {name}: {(time.time() - start) / 60:.1f} min, finished: {done}", flush=True)


if QUICK:
    run("distill_coco", ONE)
    run("coco_dinov3", ONE)
else:  # every kind of run on the full data; two are cut short, then resumed
    run("distill_coco", SHORT, minutes=8)
    run("distill_coco", SHORT)
    run("coco_dinov3", SHORT, minutes=8)
    run("coco_dinov3", SHORT)
    run("prelabeller", ONE)
"""

TRIAL_CHECKS = """
LAYERS = '''
import sys
import torch
from ultralytics import YOLO

# Only the backbone (layers 0 to 10) should move; the rest keeps its COCO weights
before, after = (YOLO(path).model.state_dict() for path in ("yolo26s.pt", sys.argv[1]))
changed = {}
for key, value in before.items():
    if key.endswith("weight"):
        new = after.get(key)
        same = new is not None and new.shape == value.shape and torch.allclose(new.float(), value.float(), atol=1e-4)
        changed.setdefault(int(key.split(".")[1]), []).append(not same)
print("share of changed weights by layer:", {k: round(sum(v) / len(v), 2) for k, v in sorted(changed.items())})
print("missing in the export:", len(set(before) - set(after)))
'''
script(LAYERS, RUNS / "distill_coco/exported_models/exported_last.pt")

BEST = RUNS / "coco_dinov3/weights/best.pt"
bdtraffic("evaluate", "coco_dinov3", "--data", DATA, "--runs", RUNS, "--out", WORK / "results")
bdtraffic("export", "--weights", BEST, "--photos", DATA / "val_dhaka_ai.txt", "--out", WORK / "onnx")
"""

TRIAL_TRACKING = """
# A moving clip made from one busy photo, to check the trackers with real detections
CLIP = '''
import sys
from pathlib import Path
import cv2
import numpy as np

data = Path(sys.argv[1])
photos = (data / "val_dhaka_ai.txt").read_text().split()
busiest = max(photos, key=lambda p: len((data / "labels" / f"{Path(p).stem}.txt").read_text().splitlines()))
photo = cv2.imread(busiest)
h, w = (side * 3 // 4 // 2 * 2 for side in photo.shape[:2])
writer = cv2.VideoWriter("/tmp/clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
for i in range(90):
    x, y = round((photo.shape[1] - w) * i / 89), round((photo.shape[0] - h) * i / 89)
    writer.write(np.ascontiguousarray(photo[y : y + h, x : x + w]))
writer.release()
print(busiest, (w, h))
'''
script(CLIP, DATA)
TRACKS, LINE = WORK / "tracks", ["--line", "0,200", "2000,200"]
bdtraffic("track", "--weights", BEST, "--video", "/tmp/clip.mp4", "--out", TRACKS, "--extra")
# Score every tracker against one of them, only to check that scoring works
bdtraffic("score", "--truth", TRACKS / "botsort.txt", "--tracks", TRACKS, "--video", "/tmp/clip.mp4")
bdtraffic("count", "--tracks", TRACKS / "botsort.csv", *LINE)
bdtraffic("draw", "--tracks", TRACKS / "botsort.csv", "--video", "/tmp/clip.mp4", *LINE, "--out", WORK / "tracked.mp4")
print(f"Total: {(time.time() - START) / 60:.0f} min")
"""


RESULTS = [
    """
## 1. Collect the finished detectors
Every detector and score comes from the training notebooks that are attached as inputs. Unfinished runs are left out.
""",
    """
import json, shutil

RUNS, SCORES, PLOTS = WORK / "runs", WORK / "results", WORK / "plots"
ALL = ["scratch", "coco", "dinov3", "coco_dinov3", "dhaka_ai_only"]
done = {p.parent.name for p in INPUT.rglob("done.json")}
DETECTORS = [name for name in ALL if name in done]
print("Finished:", ", ".join(DETECTORS) or "none")
print("Missing:", ", ".join(name for name in ALL if name not in done) or "none")
""",
    """
## 2. Score them on the validation photos
All of them are scored here, although the training notebooks did it too: those didn't measure `target_recall` yet.
- `target_map`: the mean score of the five main types (rickshaw, CNG, bus, car and motorbike)
- `target_recall`: the share of main-type vehicles found at a confidence of 0.1, the lowest the trackers use
- `target_precision`: the share of main-type detections that are right at that confidence
""",
    """
bdtraffic("evaluate", *DETECTORS, "--data", DATA, "--runs", RUNS, "--earlier", INPUT, "--out", SCORES)
for name in DETECTORS:
    source = next(p.parent for p in INPUT.rglob("done.json") if p.parent.name == name)
    (RUNS / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "results.csv", RUNS / name / "results.csv")
""",
    """
## 3. Compare them
The Dhaka-AI validation photos decide which detector is used from here on.
""",
    """
from IPython.display import Image, display

bdtraffic("plots", "--results", SCORES, "--runs", RUNS, "--out", PLOTS)
for name in ("val_detectors", "val_classes", "learning"):
    display(Image(str(PLOTS / f"{name}.png")))
""",
    """
## 4. Keep the best one
The best detector is saved in `best/` with an ONNX copy, for the clips notebook and the online demo.
""",
    """
scores = {name: json.loads((SCORES / name / "val.json").read_text())["val_dhaka_ai"]["map"] for name in DETECTORS}
winner = max(scores, key=scores.get)
weights = next(p.parent for p in INPUT.rglob("done.json") if p.parent.name == winner) / "weights" / "best.pt"
(WORK / "best").mkdir(exist_ok=True)
shutil.copyfile(weights, WORK / "best" / "best.pt")
(WORK / "best" / "detector.json").write_text(json.dumps({"detector": winner, "val_dhaka_ai_map": scores[winner]}))
print("Best detector:", winner)
bdtraffic("export", "--weights", WORK / "best/best.pt", "--photos", DATA / "val_dhaka_ai.txt", "--out", WORK / "onnx")
""",
    """
## 5. Look at some photos
Six Dhaka-AI validation photos, evenly spaced through the list, not picked for looking good.
""",
    """
EXAMPLES = '''
import sys
import cv2
from ultralytics import YOLO

weights, photo_list, out = sys.argv[1:]
photos = open(photo_list, encoding="utf-8").read().splitlines()
photos = photos[:: max(1, len(photos) // 6)][:6]
for i, result in enumerate(YOLO(weights).predict(photos, imgsz=960, conf=0.25, agnostic_nms=True, verbose=False)):
    cv2.imwrite(f"{out}/example_{i}.jpg", result.plot())
'''
script(EXAMPLES, WORK / "best/best.pt", DATA / "val_dhaka_ai.txt", PLOTS)
for path in sorted(PLOTS.glob("example_*.jpg")):
    display(Image(str(path), width=800))
""",
]

FINAL = [
    """
## 1. Collect the detectors
Fixed beforehand: the five of the comparison, and the improved one. The night detector had already been dropped.
""",
    """
import json
from IPython.display import Image, display

DETECTORS = ["scratch", "coco", "dinov3", "coco_dinov3", "dhaka_ai_only", "improved"]
missing = set(DETECTORS) - {p.parent.name for p in INPUT.rglob("done.json")}
if missing:
    raise SystemExit(f"Attach the notebooks that trained {', '.join(sorted(missing))}. No test photo was used")
size = json.loads((DATA / "counts.json").read_text()).get("photo_size")
if size != 1280:
    raise SystemExit("Attach the output of notebook 12, with the 1280-pixel photos. No test photo was used")
""",
    """
## 2. Score them on the test photos
Each detector reads the photos at its own training size: 1280 pixels for the improved one, 960 for the others.
""",
    """
RUNS, SCORES, PLOTS = Path("/tmp/bdtraffic/runs"), WORK / "results", WORK / "plots"
places = ["--data", DATA, "--runs", RUNS, "--earlier", INPUT]
bdtraffic("evaluate", *DETECTORS, *places, "--out", SCORES, "--final-test")
bdtraffic("plots", "--results", SCORES, "--runs", RUNS, "--out", PLOTS, "--final-test")
for name in ("test_detectors", "test_classes"):
    display(Image(str(PLOTS / f"{name}.png")))
""",
]

CLIPS = [
    """
# One entry per clip, by file name without the ending. Points are in pixels, measured from the top left corner
# LINES: the counting line's two ends. Without an entry: straight across, 60% of the way down
LINES = {
    "day_footbridge": ["430,800", "1230,640"],
    "day_main_road": ["200,730", "1500,730"],
    "night_main_road": ["200,760", "1700,760"],
    "day_mirpur": ["120,780", "1060,760"],
    "night_curve": ["0,620", "1920,720"],
}
BY_HAND = {}  # such as {"day": {"rickshaw": 12, "cng": 30, "bus": 8, "car": 41, "motorbike": 25, "other": 6}}
TRACKER = "bytetrack"  # used for the counts and the drawn video. Choose it on the tuning clip
""",
    """
## 1. Find the clips
Blur the clips first (`bdtraffic blur`), upload them as a **private** Kaggle dataset, and attach it.
Corrected labels go in the same dataset, named after the clip: `day.mp4` and `day_gt.zip`, as exported by CVAT
in the "MOT 1.1" format.
""",
    """
import json

clips = sorted(p for p in INPUT.rglob("*") if p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv"))
if not clips:
    raise SystemExit("No clips found. Attach the dataset with your clips")
if len({p.stem for p in clips}) < len(clips):
    raise SystemExit("Two clips have the same name")


def truth(clip):
    # Kaggle unpacks an uploaded .zip into a folder of the same name
    name = f"{clip.stem}_gt"
    found = [p for p in INPUT.rglob("gt.txt") if name in p.parts] + list(INPUT.rglob(f"{name}.zip"))
    return found[0] if found else None


for clip in clips:
    print(clip.name, "- corrected labels:", truth(clip) or "none yet")
detectors = list(INPUT.rglob("best/best.pt"))
if len(detectors) > 1:
    raise SystemExit("Attach only one notebook with a best detector: 13 if it has run, otherwise 10")
BEST = detectors[0] if detectors else None
DRAFTER = next((p.parent / "weights" / "best.pt" for p in INPUT.rglob("prelabeller/done.json")), None)
print("Detector:", BEST)
print("Model for drafts:", DRAFTER)
""",
    """
## 2. Draft labels
The larger model labels each clip that has no corrected labels yet. In CVAT, create a task with the clip and the
ten vehicle types, import `drafts/<clip>.zip` as "MOT 1.1", correct it, and export it in the same format.
""",
    """
for clip in clips:
    if DRAFTER is None or truth(clip):
        continue
    folder = WORK / "drafts" / clip.stem
    bdtraffic("track", "--weights", DRAFTER, "--video", clip, "--out", folder, "--config", "drafts")
    bdtraffic("draft", "--tracks", folder / "botsort.csv", "--out", WORK / "drafts" / f"{clip.stem}.zip")
""",
    """
## 3. Compare the trackers
All of them get the same detector. A clip with corrected labels is also scored: HOTA, MOTA, IDF1 and ID switches.
""",
    """
for clip in clips if BEST else []:
    print(f"\\n=== {clip.name}")
    folder = WORK / "tracks" / clip.stem
    bdtraffic("track", "--weights", BEST, "--video", clip, "--out", folder)
    if truth(clip):
        bdtraffic("score", "--truth", truth(clip), "--tracks", folder, "--video", clip)
""",
    """
## 4. Count the vehicles
`line` counts each vehicle once, when it crosses the line. `unique_ids` counts every ID the tracker gave out.
""",
    """
from IPython.display import Image, display

SIZE = "import cv2, sys; v = cv2.VideoCapture(sys.argv[1]); print(int(v.get(3)), int(v.get(4)))"
FRAME = '''
import sys
import cv2

video = cv2.VideoCapture(sys.argv[1])
video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
cv2.imwrite(sys.argv[2], video.read()[1])
'''
for clip in clips if BEST else []:
    print(f"\\n=== {clip.name}")
    shape = subprocess.run([sys.executable, "-c", SIZE, str(clip)], capture_output=True, text=True, check=True).stdout
    w, h = map(int, shape.split())
    line = LINES.get(clip.stem, [f"0,{h * 6 // 10}", f"{w},{h * 6 // 10}"])
    tracks = WORK / "tracks" / clip.stem / f"{TRACKER}.csv"
    by_hand = ["--by-hand", json.dumps(BY_HAND[clip.stem])] if clip.stem in BY_HAND else []
    bdtraffic("count", "--tracks", tracks, "--line", *line, *by_hand)
    drawn = WORK / f"{clip.stem}_tracked.mp4"
    bdtraffic("draw", "--tracks", tracks, "--video", clip, "--line", *line, "--out", drawn)
    script(FRAME, drawn, WORK / f"{clip.stem}_tracked.jpg")
    display(Image(str(WORK / f"{clip.stem}_tracked.jpg"), width=900))
""",
]


IMPROVE = [
    """
## 1. Find the winner of the comparison
The improved detector starts from the same weights as the winner, so the gain comes from the changes made here.
""",
    """
import json, shutil

size = json.loads((DATA / "counts.json").read_text()).get("photo_size")
if size != 1280:
    raise SystemExit("Attach the output of notebook 12, with the 1280-pixel photos, and not that of notebook 04")
winner = json.loads(next(INPUT.rglob("best/detector.json")).read_text())["detector"]
print("Winner:", winner)
if winner == "dhaka_ai_only":
    raise SystemExit("BNVD lowered the score, so this recipe, which trains on BNVD, needs a rethink first")
PRELABELLER = next(p.parent for p in INPUT.rglob("prelabeller/done.json")) / "weights" / "best.pt"
""",
    """
## 2. Fill in missing labels
The larger model adds vehicles it is at least 50% sure of and that no label covers. Only training photos change.
`labelled_share` is how many of its sure detections on validation photos have a label there.
""",
    """
from IPython.display import Image, display

NEW = WORK / "new_labels"
bdtraffic("improve", "--weights", PRELABELLER, "--data", DATA, "--out", NEW, "--earlier", INPUT)
if (NEW / "trust.json").exists():
    print((NEW / "trust.json").read_text())
for path in sorted(NEW.glob("added_*.jpg")):  # gray: already labelled, green: new
    display(Image(str(path), width=700))
""",
    """
## 3. Train
Photos at 1280 pixels, night photos and legunas shown twice, and more variation in brightness.
""",
    """
STOP_AT = START + HOURS * 3600
RUNS, SCORES, PLOTS = WORK / "runs", WORK / "results", WORK / "plots"
places = ["--data", DATA, "--runs", RUNS, "--earlier", INPUT]
bdtraffic("run", "improved", "--like", winner, *places, "--stop-at", STOP_AT)
FINISHED = (RUNS / "improved" / "done.json").exists()
if not FINISHED:
    print("Not finished. Run this notebook again with its own output attached, and it continues")
""",
    """
## 4. Compare it with the winner
Both are scored on the same 1280-pixel copies, each at its own training size. `target_recall` is the share of main-type
vehicles found at the trackers' cut-off.
""",
    """
if FINISHED:
    bdtraffic("evaluate", winner, "improved", *places, "--out", SCORES)
    bdtraffic("plots", "--results", SCORES, "--runs", RUNS, "--out", PLOTS)
    for name in ("val_detectors", "val_classes"):
        display(Image(str(PLOTS / f"{name}.png")))
""",
    """
## 5. Keep the better one
The Dhaka-AI validation score decides, as in the comparison.
""",
    """
if FINISHED:
    scores = {n: json.loads((SCORES / n / "val.json").read_text())["val_dhaka_ai"]["map"] for n in (winner, "improved")}
    better = max(scores, key=scores.get)
    print(scores, "-> keep", better)
    (WORK / "best").mkdir(exist_ok=True)
    shutil.copyfile(RUNS / better / "weights" / "best.pt", WORK / "best" / "best.pt")
    (WORK / "best" / "detector.json").write_text(json.dumps({"detector": better, "val_dhaka_ai_map": scores[better]}))
    photos = DATA / "val_dhaka_ai.txt"
    bdtraffic("export", "--weights", WORK / "best/best.pt", "--photos", photos, "--out", WORK / "onnx")
""",
]


NIGHT = [
    """
## 1. Rebuild the improved detector's training photos
The same photos and labels as in notebook 13, whose list of added labels is reused.
""",
    """
import json, shutil
from IPython.display import Image, display

size = json.loads((DATA / "counts.json").read_text()).get("photo_size")
if size != 1280:
    raise SystemExit("Attach the output of notebook 12, with the 1280-pixel photos")
if not next(INPUT.rglob("added.csv"), None):
    raise SystemExit("Attach the output of notebook 13, with the improved detector and its added labels")
# The larger model isn't needed again, because the list of added labels is there
bdtraffic("improve", "--weights", "not-needed.pt", "--data", DATA, "--out", WORK / "new_labels", "--earlier", INPUT)
""",
    """
## 2. Add night versions of day photos
Only 725 of the 8,014 training photos were taken at night. These are imitations: darker, with lamps and noise.
""",
    """
bdtraffic("night", "--data", DATA, "--out", WORK / "examples")
for path in sorted((WORK / "examples").glob("*.jpg"))[:6]:
    display(Image(str(path), width=700))
""",
    """
## 3. Train
""",
    """
STOP_AT = START + HOURS * 3600
RUNS, SCORES, PLOTS = WORK / "runs", WORK / "results", WORK / "plots"
places = ["--data", DATA, "--runs", RUNS, "--earlier", INPUT]
bdtraffic("run", "night", *places, "--stop-at", STOP_AT)
FINISHED = (RUNS / "night" / "done.json").exists()
if not FINISHED:
    print("Not finished. Run this notebook again with its own output attached, and it continues")
""",
    """
## 4. Compare it with the improved detector
It is kept if the mostly daytime Dhaka-AI score drops by no more than 0.01. The night clip then decides between the two.
""",
    """
if FINISHED:
    bdtraffic("evaluate", "improved", "night", *places, "--out", SCORES)
    bdtraffic("plots", "--results", SCORES, "--runs", RUNS, "--out", PLOTS)
    for name in ("val_detectors", "val_classes"):
        display(Image(str(PLOTS / f"{name}.png")))
    both = ("improved", "night")
    scores = {n: json.loads((SCORES / n / "val.json").read_text())["val_dhaka_ai"]["map"] for n in both}
    better = "night" if scores["night"] >= scores["improved"] - 0.01 else "improved"
    print(scores, "-> keep", better)
    (WORK / "best").mkdir(exist_ok=True)
    shutil.copyfile(RUNS / better / "weights" / "best.pt", WORK / "best" / "best.pt")
    (WORK / "best" / "detector.json").write_text(json.dumps({"detector": better, "val_dhaka_ai_map": scores[better]}))
    photos = DATA / "val_dhaka_ai.txt"
    bdtraffic("export", "--weights", WORK / "best/best.pt", "--photos", photos, "--out", WORK / "onnx")
""",
]


def package() -> str:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_LZMA) as archive:
        for pattern in PARTS:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, path.relative_to(ROOT).as_posix())
    return "\n".join(textwrap.wrap(base64.b64encode(buffer.getvalue()).decode(), 120))


def notebook(kind: str, runs: list[str], hours: float, inputs: list[str], quick: bool, size: int) -> dict:
    extras = {"data": "track", "results": "export", "final": "track", "clips": "track"}.get(
        kind, "distill,track,export"
    )
    text = {
        "data": "# YOLO data\nShrinks the photos once and packs the dataset, so the GPU notebooks start quickly.",
        "trial": "# Trial\nA short run of every part, to check the code and measure the time.",
        "train": f"# Training\nRuns: {', '.join(runs)}. Finished runs are skipped and unfinished ones resume.",
        "results": "# Detector results\nCompares the finished detectors and keeps the best one.",
        "final": "# Final test\nScores the finished detectors on photos that had no part in any choice. Run once.",
        "improve": "# Improved detector\nTackles the weak spots of the comparison: missed, small and night vehicles.",
        "night": "# Better at night\nContinues from the improved detector with many more night-like photos.",
        "clips": "# Overbridge clips\nDrafts labels, compares the trackers and counts the vehicles.",
    }[kind]
    code = [f'PACKAGE = """\n{package()}\n"""', INSTALL.replace("EXTRAS", extras)]
    code += {
        "data": [f"SIZE = {size}  # longest side of the saved photos, in pixels", BUILD],
        "trial": [f"QUICK = {quick}", UNPACK, TRIAL, TRIAL_CHECKS, TRIAL_TRACKING],
        "train": [f"RUNS = {json.dumps(runs)}\nHOURS = {hours}", UNPACK, TRAIN, SCORE],
        "results": [UNPACK, *RESULTS],
        "final": [UNPACK, *FINAL],
        "improve": [f"HOURS = {hours}", UNPACK, *IMPROVE],
        "night": [f"HOURS = {hours}", UNPACK, *NIGHT],
        "clips": CLIPS,
    }[kind]
    cells = [{"cell_type": "markdown", "metadata": {}, "source": text}]
    for source in code:
        if source.lstrip().startswith("## "):
            cells.append({"cell_type": "markdown", "metadata": {}, "source": source.strip()})
            continue
        compile(source, kind, "exec")
        cells.append(
            {"cell_type": "code", "metadata": {}, "source": source.strip(), "outputs": [], "execution_count": None}
        )
    kernel = {"display_name": "Python 3", "language": "python", "name": "python3"}
    sources = [{"sourceType": s.split(":")[0], "sourceId": int(s.split(":")[1])} for s in inputs]
    kaggle = {
        "accelerator": "none" if kind == "data" else "nvidiaTeslaT4",
        "isGpuEnabled": kind != "data",
        "isInternetEnabled": True,
        "dataSources": sources,
        "language": "python",
        "sourceType": "notebook",
    }
    metadata = {"kernelspec": kernel, "language_info": {"name": "python"}, "kaggle": kaggle}
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["data", "trial", "train", "results", "final", "improve", "night", "clips"])
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--hours", type=float, default=11, help="stop runs this long after the session starts")
    parser.add_argument("--name", help="file name")
    parser.add_argument("--inputs", nargs="*", default=[], help="Kaggle inputs, such as datasetVersion:1700550")
    parser.add_argument("--size", type=int, default=960, help="data only: longest side of the photos")
    parser.add_argument("--quick", action="store_true", help="trial only: one epoch each, no stopping")
    a = parser.parse_args()
    if (a.kind == "train") != bool(a.runs):
        parser.error("give run names for 'train', and only for 'train'")
    out = ROOT / "notebooks" / f"{a.name or a.kind}.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(notebook(a.kind, a.runs, a.hours, a.inputs, a.quick, a.size), indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1000:.0f} KB")
