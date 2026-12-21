"""Compare best checkpoints with one pass per image, without test-time augmentation.

Run with the project's Python environment, optionally with --device cpu or --device 0.
The main CSV uses standard Ultralytics metrics for test photos in their original
orientation. The rotation, small-object and Bern checks use confidence 0.25,
NMS IoU 0.70 and one-to-one matches at IoU >= 0.50, as in evaluate_rotations.py.
"""
import argparse
import csv
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from coat import best_checkpoint
from evaluate_rotations import ROOT, overlap, read_image, test_photos, turn
from ultralytics import YOLO


CASES = [
    ("V2_1536", "coat_v2_1536", 1536),
    ("V2_1536", "coat_v2_1536", 1280),
    ("V2_tuned", "coat_v2_tuned", 1280),
    ("V2_tuned", "coat_v2_tuned", 1536),
    ("V1_tuned", "coat_v1_tuned", 960),
]
BERN = "Bernisches_Historisches_Museum__Inv._Nr._1915.jpg"


def matched_ids(pred, targets):
    """Assign in descending confidence order over ALL targets before filtering by size."""
    used = set()
    for box in pred:
        score, idx = max(((overlap(box[:4], gt), j) for j, gt in enumerate(targets)
                          if j not in used), default=(0, -1))
        if score >= .50:
            used.add(idx)
    return used


def predict(model, image, size, device):
    result = model.predict(image, imgsz=size, device=device, conf=.25,
                           iou=.70, augment=False, save=False, verbose=False)[0]
    boxes = result.boxes.data.cpu().numpy()
    return boxes[np.argsort(-boxes[:, 4])].tolist()


def record(predictions, photo, targets, key, detections):
    entry = predictions.setdefault(photo.name, dict(path=str(photo.resolve()), gt=targets, pred={}))
    entry["pred"][key] = [p[:5] for p in detections]


def rotation_check(model, label, size, device, photos, predictions):
    counts = np.zeros((4, 3), dtype=int)
    small_images = small_targets = small_matches = 0
    for photo in photos:
        image, boxes = read_image(photo)
        h, w = image.shape[:2]
        small = set(np.flatnonzero(np.prod(boxes[:, 2:] - boxes[:, :2], axis=1) <= .01*w*h))
        small_images += bool(small)
        small_targets += len(small)
        for k in range(4):
            pred = predict(model, image, size, device)
            hits = matched_ids(pred, boxes)
            counts[k] += [len(hits), len(pred), len(boxes)]
            if k == 0:
                small_matches += len(hits & small)
                record(predictions, photo, boxes.tolist(), f"{label}_{size}", pred)
            if k < 3:
                boxes = turn(boxes, image.shape[1])
                image = np.ascontiguousarray(np.rot90(image))
    if counts[0, 2] == 0 or not (counts[:, 2] == counts[0, 2]).all():
        raise ValueError("Expected a nonempty and consistent set of rotation targets.")
    rows = []
    for angle, totals in zip(("0", "90", "180", "270", "90+180+270"), [*counts, counts[1:].sum(0)]):
        tp, n, total = map(int, totals)
        rows.append(dict(model=label, pixels=size, rotation_ccw=angle, matched=tp,
                         extra=n-tp, missed=total-tp, targets=total,
                         precision=tp/max(n, 1), recall=tp/total))
    return rows, dict(small_images=small_images, small_targets=small_targets,
                      small_matched=small_matches, small_recall=small_matches/small_targets if small_targets else None)


def load_bern(source, reference):
    if source is None and reference is None:
        return None, None, []
    source = source or ROOT / "inputs" / "Bern" / BERN
    reference = reference or ROOT / "inputs" / "Bern" / "ref.json"
    image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
    ref = json.loads(reference.read_text(encoding="utf-8"))
    if image is None or image.shape[:2] != (960, 960) or len(ref) != 28:
        raise ValueError("Expected the 960px Bern 1915 photo with 28 approximate reference boxes.")
    return source, image, ref


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bern", type=Path, help="Optional path to the original Bern 1915 photo")
    parser.add_argument("--ref", type=Path, help="Optional list of Bern reference boxes in JSON format")
    parser.add_argument("--out", type=Path, default=ROOT / "v2_1536_eval")
    args = parser.parse_args()
    out = args.out.resolve()
    photos = test_photos()
    source, bern, ref = load_bern(args.bern, args.ref)
    if source is not None and source.name in {p.name for p in photos}:
        parser.error("The separate Bern example must have a unique filename")
    out.mkdir(parents=True, exist_ok=True)
    # Resolve the local copy even if the project was moved after training.
    data = out / "data.yaml"
    data.write_text(f'path: {json.dumps((ROOT / "dataset").as_posix())}\n'
                    'train: images/train\nval: images/val\ntest: images/test\n'
                    'names:\n  0: coat_of_arms\n', encoding="utf-8")
    summary, rotations, predictions = [], [], {}
    for label, run, size in CASES:
        key = f"{label}_{size}"
        model = YOLO(best_checkpoint(run))
        val = model.val(data=str(data), split="test", batch=2, imgsz=size,
                        device=args.device, workers=0, project=str(out / "validation"),
                        name=key, plots=False, verbose=False, exist_ok=True)
        rows, small = rotation_check(model, label, size, args.device, photos, predictions)
        rotations.extend(rows)
        # Keep the earlier Bern comparison's integer pixel rounding.
        boxes, hits = [], set()
        if source is not None:
            pred = predict(model, bern, size, args.device)
            boxes = [list(map(round, p[:4])) + [p[4]] for p in pred]
            hits = matched_ids(boxes, ref)
            record(predictions, source, ref, key, boxes)
            predictions[source.name]["bern"] = True
        row = dict(model=label, pixels=size, precision=val.box.mp, recall=val.box.mr,
                   mAP50=val.box.map50, mAP50_95=val.box.map, inference_ms_per_image=val.speed["inference"],
                   original_recall_at_025=rows[0]["recall"], rotated_recall_at_025=rows[-1]["recall"],
                   **small, bern_matched=len(hits), bern_extra=len(boxes)-len(hits), bern_targets=len(ref))
        summary.append(row)
        print(row, flush=True)
        save_csv(out / "summary.csv", summary)
        save_csv(out / "rotations.csv", rotations)
        (out / "predictions.json").write_text(json.dumps(predictions, ensure_ascii=False),
                                               encoding="utf-8")
        del model, val
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
