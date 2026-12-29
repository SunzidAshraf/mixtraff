"""Distil DINOv3 into the YOLO backbone with LightlyTrain. Started by runs.py as its own process."""

import json
import sys
from pathlib import Path


def main(path: str) -> None:
    import lightly_train

    job = json.loads(Path(path).read_text())
    resume = (Path(job["folder"]) / "checkpoints" / "last.ckpt").exists()
    devices = job["devices"]
    lightly_train.pretrain(
        out=job["folder"],
        data=str(Path(job["data_folder"]) / "distill"),
        accelerator="gpu" if devices else "cpu",
        devices=devices or 1,
        resume_interrupted=resume,
        overwrite=not resume,  # the folder already holds config.json
        **job["distill"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
