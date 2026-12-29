from pathlib import Path

import pytest

from bdtraffic.config import load, merge

CONFIGS = Path(__file__).parents[1] / "configs"
DETECTORS = ["scratch", "coco", "dinov3", "coco_dinov3", "dhaka_ai_only"]


def test_merge_keeps_other_settings_and_the_original():
    base = {"train": {"epochs": 80, "batch": 32}}
    assert merge(base, {"train": {"epochs": 1}}) == {"train": {"epochs": 1, "batch": 32}}
    assert base["train"]["epochs"] == 80


def test_detectors_differ_only_in_weights_and_data():
    settings = [load(name, CONFIGS) for name in DETECTORS]
    assert all(s["train"] == settings[0]["train"] for s in settings)
    assert [s["data"] for s in settings] == ["both"] * 4 + ["dhaka_ai_only"]
    assert len({s["weights"] for s in settings[:4]}) == 4


def test_distillations_differ_only_in_the_starting_model():
    a, b = (load(name, CONFIGS)["distill"] for name in ("distill_scratch", "distill_coco"))
    assert (a.pop("model"), b.pop("model")) == ("ultralytics/yolo26s.yaml", "ultralytics/yolo26s.pt")
    assert a == b


@pytest.mark.parametrize("path", sorted(p.stem for p in CONFIGS.glob("[!_]*.yaml")))
def test_every_config_loads(path):
    assert load(path, CONFIGS)
