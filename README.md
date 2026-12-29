# mixtraff: vehicle detection, tracking and counting for Bangladesh

Detects, tracks and counts vehicles in mixed traffic: rickshaws, CNGs, buses, cars and motorbikes, plus five other types.

![Tracked vehicles on a Dhaka main road, with a running count](docs/day.gif)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SunzidAshraf/mixtraff/blob/main/demo/mixtraff_demo.ipynb) Try it in your browser with the example clip or your own. You need a Google account.

- **Detector:** a YOLO26s trained on two Bangladeshi datasets, chosen from six. On 481 Dhaka-AI test photos it scores 0.460 mAP50-95.
- **Tracker:** BoT-SORT came first of seven, with HOTA 82.8 and IDF1 87.8.
- **Counting:** it found 71 of the 79 vehicles that crossed a line in three clips, with 4 extra counts.

These are small tests. Each section below says how it was done and what to be careful about.

## What it compares

- **Detectors:** four YOLO26s models that differ only in their starting weights: random, COCO, DINOv3-distilled, and COCO then DINOv3-distilled. A fifth, trained on Dhaka-AI only, shows what the second dataset adds.
- **An improved detector**, trained afterwards from COCO weights, the winner on the validation photos: larger photos, more night photos, and missing training labels filled in by a larger model. It is reported apart from the five.
- **Trackers:** the seven that come with Ultralytics, all fed by the same detector.
- **Counts:** line crossings and unique IDs, checked by eye.

## Detector result

Scores on the test photos, which were used once, after every choice had been made: 481 from Dhaka-AI and 3,120 from BNVD.

| Detector | Dhaka-AI mAP50-95 | Dhaka-AI mAP50 | BNVD mAP50-95 | Main types found, Dhaka-AI |
|---|---|---|---|---|
| **Improved** | **0.460** | **0.703** | 0.620 | **82%** |
| COCO, then DINOv3 | 0.445 | 0.697 | **0.628** | 77% |
| COCO | 0.436 | 0.684 | 0.624 | 79% |
| DINOv3 | 0.391 | 0.625 | 0.574 | 74% |
| Random start | 0.382 | 0.614 | 0.547 | 74% |
| Dhaka-AI photos only | 0.342 | 0.552 | 0.297 | 73% |

The last column is the share of rickshaws, CNGs, buses, cars and motorbikes found at a confidence of 0.1, the lowest the trackers use.

- **The improved detector is used for tracking.** It was chosen on the validation photos, and the test agrees on Dhaka-AI. On BNVD it is level with the two COCO ones.
- **The second dataset helps most.** Without the BNVD photos, the score on Dhaka-AI falls to 0.342.
- **DINOv3 distillation helps a little from a random start, but not clearly on top of COCO.** COCO was ahead on the validation photos and COCO then DINOv3 on the test photos, so the two are level.
- **Imitated night photos didn't work.** Training further with 2,500 day photos darkened to look like night lowered the validation scores, also on real night photos (0.246 to 0.185). That detector was dropped before the test.

Each detector was trained once, so differences of 0.01 to 0.02 may be chance. Only 10 of the Dhaka-AI test photos were taken at night. `results/detectors_test.csv` has every score, also for day and night. The [model card](MODEL_CARD.md) shows the improved detector's scores by vehicle type and size, its speed and its limits.

## Tracking result

Scores on 5 seconds of each of three clips (two by day, one at night), 114 vehicles in all, with the improved detector. All vehicle types count as one class, and only the marked part of the road is scored (`configs/truth.yaml`).

| Tracker | HOTA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|
| **BoT-SORT** | **82.8** | **87.8** | **82.7** | 16 |
| Ultralytics tracker | 80.3 | 86.0 | 77.7 | **5** |
| FastTrack | 78.8 | 86.2 | 81.8 | 28 |
| ByteTrack | 78.6 | 85.8 | 81.4 | 26 |
| OC-SORT | 78.4 | 86.5 | 79.3 | 16 |
| TrackTrack | 78.0 | 82.9 | 71.8 | **5** |
| Deep OC-SORT | 77.6 | 85.6 | 77.8 | 21 |

- **BoT-SORT is the tracker to use here.** It is first on all three scores, and it shares first place in the counting below.
- **The Ultralytics tracker and TrackTrack swap IDs least**, but they miss more vehicles, so they also count fewer.
- **Night is harder:** BoT-SORT's HOTA is 79.4 at night, and 88.2 and 81.9 on the day clips.

**How the true boxes were made.** Two detectors, BoT-SORT and ByteTrack made the drafts, which were then corrected and checked by hand, vehicle by vehicle, with a second look at the 31 vehicles that needed more changes. The drafts lean towards our own detector and those two trackers, so read the scores as a comparison between the trackers and not against other benchmarks. On IDF1 the first five are within 2 points, and 15 seconds of video is a small test. `results/tracking.csv` has the scores for each clip, and `results/truth` the true boxes.

## Counting result

Three short clips, 42 seconds in all, two by day and one at night. 79 vehicles crossed the counting line. All trackers use the improved detector.

| Tracker | Found | Missed | Extra counts |
|---|---|---|---|
| BoT-SORT | 71 (90%) | 8 | 4 |
| ByteTrack | 71 (90%) | 8 | 4 |
| FastTrack | 71 (90%) | 8 | 4 |
| OC-SORT | 68 (86%) | 11 | 3 |
| Deep OC-SORT | 68 (86%) | 11 | 4 |
| Ultralytics tracker | 64 (81%) | 15 | 1 |
| TrackTrack | 62 (78%) | 17 | 1 |

With BoT-SORT:

- **By light:** 53 of 57 vehicles by day, 18 of 22 at night.
- **By type:** CNGs 16 of 16, cars 20 of 21, rickshaws 12 of 14, motorbikes 11 of 15, buses 1 of 1, all others 11 of 12.
- **Vehicle type:** right for 70 of the 71 it found.
- **What it missed:** four vehicles hidden behind others or a pole, two night motorbikes behind the glare of their own headlights, a motorbike beside a car, and a rickshaw picked up only after the line.
- **What it counted wrongly:** a pickup twice, a standing rickshaw twice, and a parked rickshaw when the camera moved.

**Blurring faces costs vehicles.** The first test used clips with faces and number plates blurred. The blur also covers riders, so the same detector and BoT-SORT found only 65 of the 79. Count on the original video and blur only what is shown to others.

How it was checked: one person judged a short moving picture of every possible crossing, without seeing what the program had counted. The vehicle type was filled in beforehand and corrected where wrong. The list came from all trackers, a second detector and a look through the footage. Slow vehicles and possible repeats were judged a second time, and eight repeats were joined afterwards. This was done on the blurred clips. On the originals, every extra count by BoT-SORT was looked at again, which added one motorbike to the list. A vehicle that nothing and nobody noticed would still be missing, so the real number of misses may be a little higher. With so few vehicles, a difference of one or two between trackers means nothing.

`results/crossings.csv` lists the checked crossings, and `tools/score_tracks.py` scores any tracker against them. `results/counting.csv` has the table for each clip, and `results/counting_blurred.csv` the one for the blurred clips. `tools/make_count_check.py` makes the page for the check by eye. For the tracker scores, `tools/make_box_check.py` drafts the true boxes for 5 seconds of each clip and makes a page to correct them, and `tools/score_boxes.py` scores the trackers with the corrected boxes.

![The same road at night](docs/night.jpg)

## Use

Try it on your own clip, with the improved detector in `weights/`:

```
pip install -c constraints.txt -e .
bdtraffic demo --video clip.mp4 --out result   # tracked.mp4 and counts.csv
```

Or step by step, with all seven trackers and your own counting line:

```
bdtraffic track --weights weights/improved.pt --video clip.mp4 --out tracks
bdtraffic count --tracks tracks/botsort.csv --line 0,540 1920,540
bdtraffic draw --tracks tracks/botsort.csv --video clip.mp4 --line 0,540 1920,540 --out tracked.mp4
```

The line is given as two points in pixels. A vehicle counts once, when the middle of its box's lower edge crosses it. `demo/app.py` does the same in the browser (`pip install -c constraints.txt -e ".[demo]"`, with `weights/improved.pt` in `BDTRAFFIC_WEIGHTS`).

`constraints.txt` holds the exact package versions that the tests pass with. They install on Windows, Linux and Mac with Python 3.11 to 3.14; the tests run on Windows with 3.14 and on Linux with 3.12. Leave out `-c constraints.txt` to get newer ones.

To train and compare the detectors:

```
pip install -e ".[distill,track,export,dev]"   # distillation needs Python below 3.14; without constraints.txt, as on Kaggle
bdtraffic data --prepared PREPARED --source PHOTOS --data data/yolo
bdtraffic run distill_scratch dinov3 --data data/yolo
bdtraffic evaluate dinov3 --data data/yolo
bdtraffic plots
bdtraffic improve --weights runs/prelabeller/weights/best.pt --data data/yolo --out new_labels
bdtraffic run improved --like coco --data data/yolo   # needs `bdtraffic data --size 1280`
bdtraffic export --weights runs/improved/weights/best.pt --photos data/yolo/val_dhaka_ai.txt --out onnx
```

To check trackers against true boxes, and to blur a video before showing it:

```
bdtraffic draft --tracks tracks/botsort.csv --out draft.zip   # draft labels for CVAT
bdtraffic score --truth gt.zip --tracks tracks --video clip.mp4
bdtraffic blur --video raw.mp4 --out clip.mp4 --weights weights/improved.pt   # faces and plates; look before you share
```

Every run has one settings file in `configs/`. A stopped run, for example by a Kaggle time limit, resumes when the same command is given again. `bdtraffic evaluate` uses the validation photos; the test photos need `--final-test` and are for the very end.

`pytest` runs the tests; add `-m "not slow"` for the quick ones.

## What is where

| Folder | What it holds |
|---|---|
| `src/bdtraffic` | The package behind the `bdtraffic` command |
| `weights` | The improved detector (YOLO26s, 1280 px, ten vehicle types), described in the [model card](MODEL_CARD.md) |
| `configs` | Settings for every detector, tracker and clip |
| `notebooks` | The Kaggle notebooks, in the order they ran: 01 to 03 check and prepare the photos, 04 to 10 train and compare the detectors, 11 tracks the clips, 12 and 13 make the improved detector, 14 is the night experiment, 15 the final test. `tools/make_kaggle_notebook.py` writes those from 04 on, with a copy of the package inside |
| `results` | Every score, the checked crossings and the true boxes |
| `tools` | Pages for checking counts and boxes by eye, and their scoring |
| `demo` | The Colab notebook, a web demo and a short example clip, blurred |
| `tests` | Tests, also run by GitHub on every change |

## Data

The photos aren't included. Get them from their authors:

- [Dhaka-AI](https://doi.org/10.7910/DVN/POREXF): A. Shihavuddin and M. R. A. Rashid, 2020
- [BNVD](https://www.kaggle.com/datasets/sahabipin/bangladeshi-native-vehicle-dataset): B. Saha and others, *Bangladeshi Native Vehicle Detection in Wild*, [arXiv:2405.12150](https://arxiv.org/abs/2405.12150), 2024. Used with the authors' permission, which covers training and publishing the code, results and trained models. If you use these models, please cite their paper:

```bibtex
@misc{saha2024bangladeshinativevehicledetection,
  title         = {Bangladeshi Native Vehicle Detection in Wild},
  author        = {Bipin Saha and Md. Johirul Islam and Shaikh Khaled Mostaque and Aditya Bhowmik and Tapodhir Karmakar Taton and Md. Nakib Hayat Chowdhury and Mamun Bin Ibne Reaz},
  year          = {2024},
  eprint        = {2405.12150},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2405.12150}
}
```

The video clips are free footage from Pexels by Somogro Bangladesh, Jubayer Hossain and Ferdous Hasan. `configs/clips.csv` links to each one. In the pictures here, faces and number plates are blurred.

## Credits and licence

The pipeline idea comes from Group 04's CSE445 report on tracking fish at the OBSEA observatory, East West University. This code is new.

AGPL-3.0, as Ultralytics and LightlyTrain require. The detector in `weights/` started from COCO weights, so nothing in it comes from DINOv3. Weights that you distil from DINOv3 yourself also carry the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
