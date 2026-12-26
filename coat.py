"""Train a single-class detector, evaluate a selected checkpoint, or locate coats of arms."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "pretrained" / "yolov8n.pt"
MODELS = ("coat", "coat_v1_tuned", "coat_v2", "coat_v2_tuned", "coat_v2_1536")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".config"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".config" / "matplotlib"))


def best_checkpoint(run="coat", runs=None):
    """Prefer local training results for inference, then packaged weights."""
    root = HERE / "runs" if runs is None else Path(runs)
    local = root / run / "weights" / "best.pt"
    if local.is_file() or root.resolve() != (HERE / "runs").resolve():
        return local
    return HERE / "weights" / run / "best.pt"


@contextmanager
def keep_awake():
    """Prevent automatic sleep during long Windows runs."""
    if os.name != "nt":
        yield
        return
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "test", "predict"))
    p.add_argument("--data", type=Path, default=HERE/"dataset"/"data.yaml")
    p.add_argument("--runs", type=Path, default=HERE/"runs",
                   help="Run directory. A custom directory disables the packaged checkpoint fallback.")
    p.add_argument("--model", choices=MODELS, help="Checkpoint name for predict/test (default: coat)")
    p.add_argument("--weights", type=Path, help="Explicit checkpoint path, overriding --model")
    p.add_argument("--source", type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=2, help="Training data loader workers (0 for low RAM)")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", default="0", help="GPU index or cpu")
    p.add_argument("--conf", type=float, default=0.25)
    a = p.parse_args()
    if a.action == "predict" and not a.source:
        p.error("Supply --source with an image or directory")
    if a.action == "train" and a.model:
        p.error("Use --weights to choose a training checkpoint. --model is for predict/test.")
    weights = a.weights or (BASE if a.action == "train" else best_checkpoint(a.model or "coat", a.runs))
    if not weights.is_file():
        p.error(f"Missing checkpoint: {weights}. Use --weights with a local .pt file.")
    if a.action != "predict" and not a.data.is_file():
        p.error(f"Missing dataset: {a.data}")
    a.runs.mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(str(weights.resolve()))
    shared = dict(imgsz=a.imgsz, device=a.device, project=str(a.runs.resolve()), exist_ok=False)
    if a.action == "train":
        model.train(data=str(a.data.resolve()), epochs=a.epochs, batch=a.batch, workers=a.workers,
                    seed=42, patience=12, name="coat", amp=True, plots=True,
                    fliplr=0.0, mosaic=0.4, close_mosaic=min(8, a.epochs//4), **shared)
        print("Best checkpoint:", model.trainer.best)
    elif a.action == "test":
        metrics = model.val(data=str(a.data.resolve()), split="test", batch=a.batch,
                            workers=0, plots=True, name="test", **shared)
        print("Test mAP50:", metrics.box.map50, "mAP50-95:", metrics.box.map)
    else:
        for _ in model.predict(source=str(a.source.resolve()), conf=a.conf, save=True,
                               save_txt=True, save_conf=True, name="predictions", stream=True, **shared):
            pass
        print("Predictions:", model.predictor.save_dir)


if __name__ == "__main__":
    with keep_awake():
        main()
