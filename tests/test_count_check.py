"""The count-check page: every possible crossing is offered once."""

import importlib.util
from pathlib import Path

import pandas as pd

spec = importlib.util.spec_from_file_location("tool", Path(__file__).parents[1] / "tools/make_count_check.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

A, B = (0, 200), (400, 200)


def car(frames, number=1, x=100):
    """A car that drives down 5 pixels a frame. Its wheels reach the line at frame 30."""
    rows = [(f, number, x, f * 5, 60, 50, 0.9, "car") for f in frames]
    return pd.DataFrame(rows, columns=["frame", "id", "x", "y", "w", "h", "conf", "type"])


def test_the_same_car_from_two_trackers_is_offered_once():
    found = tool.candidates({"one": car(range(1, 61)), "two": car(range(5, 61), number=7)}, A, B)
    assert [(c["frame"], c["counted_by"], c["near"]) for c in found] == [(30, [["one", "car"], ["two", "car"]], [])]


def test_a_car_found_after_the_line_is_still_offered():
    found = tool.candidates({"one": car(range(40, 61))}, A, B)
    assert [(c["counted_by"], c["near"]) for c in found] == [([], ["one"])]
    assert abs(found[0]["frame"] - 30) <= 1


def test_two_cars_side_by_side_are_offered_separately():
    both = pd.concat([car(range(1, 61)), car(range(1, 61), number=2, x=200)])
    assert len(tool.candidates({"one": both, "two": both}, A, B)) == 2
