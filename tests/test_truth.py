import pandas as pd
import pytest

from bdtraffic.truth import cut_to_zone, draft_boxes, fuse, in_zone, join_tracks, read_checked

SQUARE = [[0, 0], [100, 0], [100, 100], [0, 100]]


def track(number, frames, x=0.0, step=5.0, w=40.0):
    return pd.DataFrame(
        [(f, number, x + step * f, 50.0, w, 30.0, 0.9, "car") for f in frames],
        columns=["frame", "id", "x", "y", "w", "h", "conf", "type"],
    )


def test_fuse_averages_boxes_that_agree_and_keeps_the_others():
    out = fuse(track(1, [1]), pd.concat([track(1, [1], x=4), track(1, [1], x=500), track(1, [2])]))
    assert sorted(out["x"]) == [7, 10, 505] and len(out[out["frame"] == 2]) == 1


def test_tracks_of_one_vehicle_are_joined_and_others_stay_apart():
    whole = pd.concat([track(1, range(1, 31)), track(2, range(1, 31), x=300)])
    halves = pd.concat([track(5, range(1, 16)), track(6, range(16, 31)), track(7, range(1, 31), x=300)])
    assert join_tracks([whole, halves]) == [[(0, 1), (1, 5), (1, 6)], [(0, 2), (1, 7)]]


def test_draft_uses_detected_boxes_and_fills_only_gaps():
    guess = track(1, range(1, 31), w=60)  # the tracker's box is too wide
    seen = track(0, [f for f in range(4, 26) if f not in (10, 11, 12)])
    [out] = draft_boxes([guess], seen, first=2, last=30)
    assert out["start"] == 4 and len(out["boxes"]) == 22 and out["detected"] == 19 and out["type"] == "car"
    assert out["boxes"][7] == pytest.approx([55, 50, 40, 30])  # frame 11, between two detections


def test_in_zone_uses_the_middle_of_the_lower_edge():
    assert in_zone([[40, 50, 20, 40], [40, 70, 20, 40], [90, 50, 40, 40]], SQUARE).tolist() == [True, False, False]


def vehicle(number, state="good", same=None, start=1, kind="car", box=(10, 10, 20, 20), frames=3):
    return {"id": number, "state": state, "same": same, "start": start, "type": kind, "boxes": [list(box)] * frames}


def test_checked_boxes_are_joined_removed_and_cut_at_the_edges():
    out = read_checked(
        [
            vehicle(1, state="", same=2, start=3, kind="bus"),
            vehicle(2, box=(-5, 10, 20, 20)),
            vehicle(3, state="gone"),
            vehicle(4, state="", same=3),
        ],
        size=(640, 480),
    )
    assert out["frame"].tolist() == [1, 2, 3, 4, 5] and set(out["id"]) == {2} and set(out["type"]) == {"car"}
    assert out["x"].tolist() == [0, 0, 0, 10, 10] and out["w"].tolist() == [15, 15, 15, 20, 20]


def test_unchecked_vehicles_are_refused():
    with pytest.raises(ValueError, match=r"\[7\]"):
        read_checked([vehicle(7, state="")], (640, 480))


def test_boxes_at_the_zone_edge_follow_the_truth():
    truth = pd.concat([track(1, [1], x=35), track(2, [1], x=85)])  # middles at 60 (in) and 110 (out)
    tracks = pd.concat([track(1, [1], x=36), track(2, [1], x=74), track(3, [1], x=300), track(4, [1], x=-20)])
    kept, scored = cut_to_zone(truth, tracks, SQUARE)
    assert kept["id"].tolist() == [1] and scored["id"].tolist() == [1, 4]
