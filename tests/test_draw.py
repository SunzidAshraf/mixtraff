import cv2
import numpy as np
from test_count import tracks

from bdtraffic.draw import draw


def test_every_frame_is_kept_and_drawn_on(tmp_path):
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 480))
    for _ in range(4):
        writer.write(np.zeros((480, 640, 3), np.uint8))
    writer.release()
    path = tracks((1, "bus", 300, [200, 230, 260]), (2, "leguna", 400, [200, 210, 220]))
    out = draw(clip, path, tmp_path / "out.mp4", ((0, 240), (640, 240)))
    video, frames = cv2.VideoCapture(str(out)), []
    while (image := video.read()[1]) is not None:
        frames.append(image)
    assert len(frames) == 4
    assert frames[0][185:205, 285:315].max() > 100  # the box is there in frame 1
    assert frames[3][255:270, 285:315].max() < 60  # and gone in frame 4, where the track has ended
