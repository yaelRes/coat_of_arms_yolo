"""Train YOLOv8s on the unchanged V1 split or evaluate both detectors."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import coat

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
YAML = HERE / "dataset" / "data.yaml"
START = HERE / "pretrained" / "yolov8s.pt"
SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
BERN = HERE / "inputs" / "Bern"
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"


def train(resume, device="0"):
    from ultralytics import YOLO
    if resume:
        model = YOLO(RUNS / "coat_v2/weights/last.pt")
        model.train(resume=True, device=device)
    else:
        if (RUNS / "coat_v2").exists():
            raise SystemExit("V2 folder exists. Use resume only for an interrupted run.")
        if not START.is_file() or not YAML.is_file():
            raise SystemExit(f"Training requires both {START} and {YAML}.")
        if hashlib.sha256(START.read_bytes()).hexdigest() != SHA:
            raise SystemExit("Pretrained file does not match the official v8.4.0 release.")
        model = YOLO(START)
        model.train(data=str(YAML), project=str(RUNS), name="coat_v2", exist_ok=False,
                    epochs=100, patience=12, batch=2, imgsz=1280, multi_scale=0.10,
                    degrees=180, fliplr=0, flipud=0, scale=0.35, translate=0.05,
                    seed=42, workers=2, device=device, amp=True, mosaic=0.4, close_mosaic=8,
                    plots=True)
    print("Best V2 weights", model.trainer.best)


def evaluate(tuned=False, first=False, device="0"):
    from ultralytics import YOLO
    comparison = HERE / "model_comparison.csv"
    sources = sorted(p for p in BERN.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    versions = [("V1", "coat"), ("V2", "coat_v2")]
    if tuned:
        tag = "V1_tuned" if first else "V2_tuned"
        versions = [(tag, "coat_" + tag.lower())]
    rows = []
    if comparison.is_file():
        updating = {version for version, _ in versions}
        with comparison.open(encoding="utf-8") as f:
            rows = [row for row in csv.DictReader(f) if row["model"] not in updating]
    for version, run in versions:
        model = YOLO(coat.best_checkpoint(run, RUNS))
        for size in (960,1280):
            name = f"{version}_{size}"
            metrics = model.val(data=str(YAML), split="test", batch=2, imgsz=size,
                                device=device, workers=0, project=str(RUNS/"comparison"),
                                name=name, plots=True, exist_ok=False)
            row = dict(model=version, pixels=size, precision=metrics.box.mp, recall=metrics.box.mr,
                       mAP50=metrics.box.map50, mAP50_95=metrics.box.map,
                       inference_ms_per_image=metrics.speed["inference"])
            rows.append(row)
            print(row)
            with comparison.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerows(rows)
            # Keep rotation-ensemble results separate. These are single passes.
            if not sources:
                continue
            result = {}
            for source in sources:
                pred = model.predict(str(source), device=device, imgsz=size, conf=.25, iou=.7,
                                     verbose=False, save=False, augment=False)[0]
                result[source.relative_to(HERE).as_posix()] = [
                    dict(bbox=[round(v) for v in box[:4]], crop=None, confidence=round(box[4],6))
                    for box in pred.boxes.data.cpu().tolist()]
            (HERE/f"Bern_{name}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train","resume","evaluate","evaluate-tuned","evaluate-v1-tuned"])
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    args = parser.parse_args()
    os.chdir(HERE)
    with coat.keep_awake():
        if args.action.startswith("evaluate"):
            evaluate(args.action.endswith("-tuned"), first=args.action == "evaluate-v1-tuned",
                     device=args.device)
        else:
            train(args.action == "resume", device=args.device)
