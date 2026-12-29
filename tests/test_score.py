import pytest

pytest.importorskip("trackeval")

from bdtraffic.score import score, score_clips  # noqa: E402
from bdtraffic.track import save_tracks  # noqa: E402


def write(folder, name, ids):
    """Two vehicles for ten frames. `ids` gives the two IDs in each frame."""
    rows = [
        (f, i, 100 * n + 5 * f, 50, 40, 30, 0.9, "car")
        for f, pair in enumerate(ids, 1)
        for n, i in enumerate(pair)
        if i
    ]
    save_tracks(rows, folder, name)
    return folder / f"{name}.txt"


def test_perfect_switched_and_missing_tracks(tmp_path):
    truth = write(tmp_path, "truth", [(1, 2)] * 10)
    files = {
        "perfect": write(tmp_path, "perfect", [(7, 8)] * 10),
        "switched": write(tmp_path, "switched", [(1, 2)] * 5 + [(3, 2)] * 5),
        "missing": write(tmp_path, "missing", [(1, None)] * 10),
        "empty": write(tmp_path, "empty", []),
    }
    out = score(truth, files, frames=10, size=(640, 480)).set_index("tracker")
    assert out.loc["perfect", ["HOTA", "MOTA", "IDF1"]].tolist() == pytest.approx([100, 100, 100])
    assert out["id_switches"].to_dict() == {"perfect": 0, "switched": 1, "missing": 0, "empty": 0}
    assert out.loc["missing", "MOTA"] == pytest.approx(50)
    assert out.loc["switched", "DetA"] == pytest.approx(100) and out.loc["switched", "AssA"] < 100
    assert out.loc["empty", "HOTA"] == 0
    assert out.loc["switched", "ids"] == 3 and (out["true_ids"] == 2).all()


def test_truth_outside_the_clip_is_refused(tmp_path):
    truth = write(tmp_path, "truth", [(1, 2)] * 10)
    with pytest.raises(ValueError, match="1 to 9"):
        score(truth, {}, frames=9, size=(640, 480))


def test_several_clips_are_scored_together(tmp_path):
    clips = {}
    for clip, ids in {"one": [(1, 2)] * 10, "two": [(1, None)] * 10}.items():
        folder = tmp_path / clip
        folder.mkdir()
        clips[clip] = (write(folder, "truth", [(1, 2)] * 10), {"some": write(folder, "some", ids)}, 10)
    [row] = score_clips(clips, (640, 480)).to_dict("records")
    assert row["MOTA"] == pytest.approx(75) and row["true_ids"] == 4
