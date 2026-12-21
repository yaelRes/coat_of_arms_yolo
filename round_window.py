"""Inference for tightly cropped, centered circular windows with similar shields around the rim.
Run with the project Python: python round_window.py PHOTO.jpg --out results.json
No reference annotations or expected count are used by the detector.
"""
import argparse
import json
import math
import statistics
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "inputs" / "Bern" / "Bernisches_Historisches_Museum__Inv._Nr._1915.jpg"


def iou(a, b):
    x, y, r, d = a["bbox"]
    l, t, h, g = b["bbox"]
    z = max(0, min(h,r)-max(x,l))*max(0,min(g,d)-max(y,t))
    return z / max(1,(r-x)*(d-y)+(h-l)*(g-t)-z)


def detect(model, photo, device=None):
    im = cv2.imdecode(np.fromfile(photo, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Unreadable image")
    h, w = im.shape[:2]
    center = np.array([w/2, h/2])
    radius = min(w,h)/2
    inner, rim = [], []
    for size in (960, 640, 800, 1120, 1280, 1600):
        for angle in range(0,360,15):
            mat = cv2.getRotationMatrix2D(tuple(center),angle,1)
            rotated = cv2.warpAffine(im,mat,(w,h),borderValue=(255,255,255))
            pred = model.predict(rotated, conf=.25, iou=.7, imgsz=size, device=device, verbose=False, save=False)[0]
            for x,y,r,d,score,_ in pred.boxes.data.cpu().tolist():
                # Rotate the box center back and use an inscribed ellipse to approximate
                # the shield extent. Using a rotated rectangle's outer bounds inflates it.
                c = cv2.invertAffineTransform(mat) @ [(x+r)/2,(y+d)/2,1]
                half = np.array([r-x,d-y]) / 2
                ext = np.sqrt((mat[:,:2].T**2) @ (half**2))
                box = np.r_[c-ext,c+ext].round().clip(0,[w,h,w,h]).astype(int).tolist()
                l,t,u,b = box
                if l>=u or t>=b:
                    continue
                row = dict(bbox=box,crop=None,confidence=round(score,6),angle=angle,imgsz=size)
                if math.hypot((l+u)/2-w/2,(t+b)/2-h/2) > .65*radius:
                    rim.append(row)
                elif angle==0 and size==960:
                    inner.append(row)

    def side(row):
        l,t,r,b = row['bbox']
        return math.sqrt((r-l)*(b-t))

    if rim:
        med = statistics.median(map(side,rim))
        rim = [a for a in rim if .75*med < side(a) < 1.25*med]
    kept = []
    for a in sorted(inner+rim,key=lambda a:-a['confidence']):
        if not any(iou(a,b)>.35 for b in kept):
            kept.append(a)
    return kept


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo',nargs='?',type=Path,default=DEFAULT)
    parser.add_argument('--out',type=Path,default=HERE/'runs/bern/round_window.json')
    parser.add_argument('--weights', type=Path, default=HERE/'runs/coat/weights/best.pt')
    parser.add_argument('--device', help='CUDA index or cpu. Defaults to automatic selection.')
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != '.json':
        parser.error('Choose a new .json output path.')
    for path in (args.photo, args.weights):
        if not path.is_file():
            parser.error(f'Missing file: {path}')
    import coat  # Apply the local Ultralytics configuration before importing YOLO.
    from ultralytics import YOLO
    results = detect(YOLO(args.weights), args.photo, device=args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x',encoding='utf-8') as fh:
        json.dump({args.photo.name:results},fh,indent=2,ensure_ascii=False)
    print(len(results),'boxes saved to',args.out)
