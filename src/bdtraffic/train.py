"""Fine-tune one YOLO detector. Started by runs.py as its own process."""

import json
import sys
from pathlib import Path


def resume(last: Path) -> None:
    from ultralytics import YOLO
    from ultralytics.utils.patches import torch_load
    from ultralytics.utils.torch_utils import strip_optimizer

    saved = torch_load(last, map_location="cpu")
    if saved["epoch"] == -1 or saved["epoch"] + 1 >= saved["train_args"]["epochs"]:
        # Stopped during the last check, after all epochs were done: only the clean-up is left
        for path in (last, last.with_name("best.pt")):
            strip_optimizer(path)
        return
    YOLO(last).train(resume=True)


def main(path: str) -> None:
    from ultralytics import YOLO

    job = json.loads(Path(path).read_text())
    folder = Path(job["folder"])
    last = folder / "weights" / "last.pt"
    if last.exists():
        resume(last)
        return
    YOLO(job["weights"]).train(
        data=str(Path(job["data_folder"]) / f"{job['data']}.yaml"),
        project=str(folder.parent),
        name=folder.name,
        exist_ok=True,
        device=job["devices"] or "cpu",
        plots=True,
        **job["train"],
    )


if __name__ == "__main__":
    main(sys.argv[1])
