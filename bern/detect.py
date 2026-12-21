"""Predict coats of arms in a flat folder of JPEG or PNG photos."""
import argparse
import json
from pathlib import Path

from . import PREDICTIONS, ROOT, SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--weights", type=Path, default=ROOT / "runs/coat/weights/best.pt")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--device", help="CUDA index or cpu. Defaults to automatic selection.")
    parser.add_argument("--out", type=Path, default=PREDICTIONS)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".json":
        parser.error("Choose a new .json output path.")
    if not args.weights.is_file():
        parser.error(f"Missing model weights: {args.weights}")
    if not args.source.is_dir():
        parser.error(f"Missing source directory: {args.source}")
    photos = sorted(p for p in args.source.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos:
        parser.error(f"No JPEG or PNG photos found in {args.source}")

    import coat  # Configure Ultralytics before importing YOLO.
    from ultralytics import YOLO

    model = YOLO(args.weights)
    data = {}
    for photo in photos:
        prediction = model.predict(str(photo), device=args.device, imgsz=args.imgsz,
                                   conf=args.conf, iou=.7, verbose=False, save=False)[0]
        boxes = []
        for x1, y1, x2, y2, confidence, cls in prediction.boxes.data.cpu().tolist():
            if cls != 0:
                raise ValueError("Expected a single-class coat-of-arms checkpoint.")
            bbox = [round(x) for x in (x1, y1, x2, y2)]
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                boxes.append(dict(bbox=bbox, crop=None, confidence=round(confidence, 6)))
        data[photo.name] = boxes

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"{len(data)} images, {sum(map(len, data.values()))} boxes saved to {args.out}")


if __name__ == "__main__":
    main()
