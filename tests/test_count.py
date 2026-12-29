import pandas as pd
import pytest

from bdtraffic.count import check_counts, crosses, crossings, found_by_type, match_crossings, report, vehicle_types
from bdtraffic.track import COLUMNS

LINE = (0.0, 100.0), (200.0, 100.0)


def tracks(*paths):
    """Each path: id, type and the heights of the box's lower edge, frame by frame. Boxes are 20 wide and 10 high."""
    rows = [
        (frame, i, x - 10, y - 10, 20, 10, 0.9, kind)
        for i, kind, x, heights in paths
        for frame, y in enumerate(heights, 1)
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def test_crosses_both_ways_and_misses():
    assert crosses((50, 90), (50, 110), *LINE) == -crosses((50, 110), (50, 90), *LINE) != 0
    assert crosses((50, 80), (50, 90), *LINE) == 0
    assert crosses((250, 90), (250, 110), *LINE) == 0  # passes beyond the end of the line


def test_each_id_counts_once_even_when_it_wobbles():
    found = crossings(tracks((1, "bus", 50, [90, 110, 90, 110])), *LINE)
    assert len(found) == 1


def test_stopping_exactly_on_the_line_counts_once():
    assert len(crossings(tracks((1, "bus", 50, [90, 100, 100, 110])), *LINE)) == 1


def test_a_gap_in_the_track_still_counts():
    path = tracks((1, "cng", 50, [80, 90, 95, 120, 130]))
    assert len(crossings(path[path["frame"] != 3], *LINE)) == 1


def test_type_is_decided_by_total_confidence():
    path = tracks((1, "car", 50, [80, 90, 110]))
    path.loc[0, "type"] = "truck"
    assert vehicle_types(path)[1] == "car"


def test_an_id_switch_inflates_unique_ids_but_not_the_line_count():
    path = tracks((1, "bus", 50, [60, 70, 80]), (2, "bus", 50, [80, 90, 110]), (3, "truck", 80, [90, 110]))
    out = report(path, *LINE, by_hand={"bus": 1, "other": 1})
    assert out.loc["bus", ["line", "unique_ids", "by_hand"]].tolist() == [1, 2, 1]
    assert out.loc["other", "line_error"] == 0
    assert out.loc["total", "unique_ids_error"] == 1


def test_a_misspelt_type_is_refused():
    with pytest.raises(ValueError, match="riksha"):
        report(tracks((1, "bus", 50, [90, 110])), *LINE, by_hand={"riksha": 3})


def test_a_repeated_vehicle_is_one_vehicle_and_its_second_count_is_extra():
    seen = [
        {"name": "1", "counted_by": [["a", "truck"]]},
        {"name": "2", "counted_by": [["a", "bus"], ["b", "bus"]]},  # the same truck again
        {"name": "3", "counted_by": [["b", "car"]]},  # parked
        {"name": "4", "counted_by": []},
        {"name": "5", "counted_by": [["a", "car"]]},  # can't tell, so left out
    ]
    given = {"1": "crossed", "2": "same", "3": "no", "4": "crossed", "5": "unsure"}
    kinds = {"1": "other", "2": "other", "3": "car", "4": "motorbike", "5": "car"}
    answers = {"answers": given, "types": kinds, "same_as": {"2": "1"}}
    out = check_counts(seen, answers)
    assert out.loc["a"].to_dict() == {"vehicles": 2, "counted": 2, "right": 1, "extra": 1, "missed": 1, "right_type": 1}
    assert out.loc["b"].to_dict() == {"vehicles": 2, "counted": 2, "right": 1, "extra": 1, "missed": 1, "right_type": 0}
    found = found_by_type(seen, answers, "a")
    assert found.loc["other"].tolist() == [1, 1] and found.loc["motorbike"].tolist() == [1, 0]
    assert found["vehicles"].sum() == 2


def test_counts_are_paired_with_the_nearest_checked_crossing_once():
    seen = tracks((1, "bus", 50, [80, 90, 110]), (2, "car", 60, [80, 90, 110]), (3, "truck", 190, [80, 90, 110]))
    checked = pd.DataFrame({"frame": [4, 40], "along": [52, 52], "type": ["bus", "motorbike"]})
    out = match_crossings(seen, checked, *LINE)
    assert out[["checked", "id"]].fillna(-1).astype(int).values.tolist() == [[0, 1], [1, -1], [-1, 2], [-1, 3]]
    assert out["given_type"].fillna("").tolist() == ["bus", "", "car", "other"]
    assert match_crossings(seen[seen["id"] == 9], checked, *LINE)["checked"].tolist() == [0, 1]  # no tracks at all


def test_a_slow_vehicle_counted_much_later_is_still_the_checked_one():
    creeping = tracks((1, "rickshaw", 50, [95] * 40 + [105]), (2, "rickshaw", 90, [95] * 40 + [105]))
    checked = pd.DataFrame({"frame": [5], "along": [52], "type": ["rickshaw"]})
    out = match_crossings(creeping, checked, *LINE)
    assert out[["checked", "id"]].fillna(-1).astype(int).values.tolist() == [[0, 1], [-1, 2]]
