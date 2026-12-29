# Model card: the improved detector

`weights/improved.pt` finds vehicles in photos and video of Bangladeshi roads and names their type. It is the detector behind the tracking and counting results in the [README](README.md).

| | |
|---|---|
| Model | YOLO26s, 10 million parameters, 20 MB |
| Input | Photos or video frames, resized to 1280 pixels on the longest side |
| Output | A box, a type and a confidence for each vehicle |
| Types | Rickshaw, CNG, bus, car, motorbike, easybike, truck, bicycle, leguna, other |
| Trained | December 2026, with Ultralytics 8.4.255 |
| Licence | AGPL-3.0 |

## What it is for

- Counting and tracking vehicles in recorded clips of mixed traffic, for study and research.
- A starting point for training on your own road or camera.

It is **not** meant for:

- Fining, policing or identifying people or vehicles. It doesn't read number plates or recognise faces.
- Safety systems, such as driver assistance or signal control. It misses vehicles.
- Traffic figures that decisions rest on, unless you first check a sample from the same camera by eye.

## How to use it

```python
from ultralytics import YOLO

model = YOLO("weights/improved.pt")
results = model.predict("photo.jpg", imgsz=1280, conf=0.25)
```

For tracking, use a confidence of 0.1 and one box per vehicle (`agnostic_nms=True`), as in `configs/tracking.yaml`. The README shows how to track and count.

## Training

- **Photos:** 8,014 from two public datasets, Dhaka-AI (2,031) and BNVD (5,983). 725 of them were taken at night.
- **Starting weights:** YOLO26s trained on COCO.
- **Added labels:** many photos show a clear vehicle without a label. A larger detector, YOLO26m, added 3,385 labels that it was at least 50% sure of. Nobody checked these one by one. On validation photos, 95% of such sure detections matched an existing label.
- **Rare cases:** night photos and photos with a leguna were shown twice.
- **Length:** 70 epochs at 1280 pixels, one run with seed 42, about 6 hours on two T4 GPUs. The settings are in `configs/improved.yaml`.

It was chosen because it had the best score on the Dhaka-AI validation photos.

## Results

The test photos were used once, after every choice had been made. Near-identical photos never fall in both training and test, but some BNVD photos from the same trip may, so the Dhaka-AI scores are the safer guide.

| Test photos | Number | mAP50-95 | mAP50 |
|---|---|---|---|
| Dhaka-AI | 481 | 0.460 | 0.703 |
| BNVD, all | 3,120 | 0.620 | 0.837 |
| BNVD, day | 2,822 | 0.618 | 0.837 |
| BNVD, night | 298 | 0.531 | 0.729 |

### By type

"Found" is the share of vehicles found at a confidence of 0.1, the lowest the trackers use.

| Type | Dhaka-AI vehicles | mAP50-95 | Found | BNVD vehicles | mAP50-95 | Found |
|---|---|---|---|---|---|---|
| Rickshaw | 442 | 0.510 | 74% | 1,456 | 0.695 | 93% |
| CNG | 489 | 0.596 | 87% | 1,115 | 0.644 | 90% |
| Bus | 438 | 0.439 | 69% | 605 | 0.592 | 83% |
| Car | 988 | 0.626 | 89% | 1,308 | 0.611 | 89% |
| Motorbike | 438 | 0.395 | 81% | 1,015 | 0.509 | 86% |
| Easybike | 54 | 0.442 | 61% | 743 | 0.733 | 96% |
| Truck | 386 | 0.443 | 70% | 1,344 | 0.605 | 82% |
| Bicycle | 62 | 0.297 | 71% | 411 | 0.448 | 76% |
| Leguna | 25 | 0.473 | 52% | 172 | 0.762 | 93% |
| Other | 24 | 0.373 | 79% | 1,385 | 0.602 | 90% |

Scores that rest on only a few dozen vehicles are rough. `results/improved_by_type.csv` also has day, night and precision.

### By size in the photo

| Size | Dhaka-AI mAP50-95 | BNVD mAP50-95 |
|---|---|---|
| Small, under 32 × 32 pixels | 0.284 | 0.283 |
| Medium, up to 96 × 96 pixels | 0.457 | 0.484 |
| Large | 0.651 | 0.693 |

### On video

With BoT-SORT, it counted 71 of 79 vehicles in three short clips, with 4 extra counts: 53 of 57 by day and 18 of 22 at night.

### Speed

| Computer | Speed |
|---|---|
| Laptop processor (Intel i5-13420H) | About 3.6 frames a second, detection only |
| Kaggle T4 GPU | About 24 frames a second with ByteTrack, 15 with BoT-SORT |

An ONNX export agreed with this file on all boxes in 50 validation photos. `bdtraffic export` makes one.

## Limits

- **Small and far vehicles** are often missed, and so are vehicles hidden behind others.
- **Night is weaker.** Headlight glare hides motorbikes that face the camera. The Dhaka-AI test has only 10 night photos.
- **Blurred video:** blurring faces before detection also hides riders, so fewer rickshaws and motorbikes are found. Detect first, then blur what you share.
- **Camera angle:** most training photos were taken near street level. It worked on three clips filmed from above, but a steeper view may be harder.
- **Other places:** it was trained only on Bangladeshi roads. Test it before using it elsewhere.
- **Mixed-up names:** the two datasets name some vehicles differently, so rarer types were merged by rule. "Other" holds unlike things, such as pedal carts and power tillers.
- **Small differences:** it was trained once, so a difference of 0.01 to 0.02 from another detector may be chance.

## Privacy

The training photos show public roads, and people and number plates can be seen in them. The photos aren't in this repository. If you use the detector on your own video, follow the rules of the place where you film, and blur faces and plates before you share anything. `bdtraffic blur` helps, but look at the result yourself.

## Licences and credit

The detector is shared under AGPL-3.0, as Ultralytics requires. Closed-source use may need a paid Ultralytics licence.

- **Dhaka-AI** (A. Shihavuddin and M. R. A. Rashid, 2020) is [CC0 1.0](https://doi.org/10.7910/DVN/POREXF).
- **BNVD** was used with its authors' permission, which covers publishing trained models. If you use this detector, please cite [their paper](https://arxiv.org/abs/2405.12150). The README has the BibTeX entry.
