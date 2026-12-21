"""Fine-tune the reviewed YOLOv8s quarter-turn checkpoint at 1536 pixels."""
import argparse
import os
from pathlib import Path

from coat import keep_awake
from v2 import RUNS, YAML
from tune_v2 import QuarterTurnTrainer
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--name', default='coat_v2_1536')
    parser.add_argument('--device', default='0', help='GPU index or cpu')
    parser.add_argument('--resume', action='store_true', help='Resume an interrupted run')
    args = parser.parse_args()
    run = RUNS / args.name
    if args.resume:
        model = YOLO(run / 'weights/last.pt')
        model.train(trainer=QuarterTurnTrainer, resume=True, device=args.device)
    else:
        if run.exists():
            raise SystemExit(f'{run} exists. Resume it or supply a fresh --name.')
        source = RUNS / 'coat_v2_tuned/weights/best.pt'
        if not source.is_file() or not YAML.is_file():
            raise SystemExit(f'Missing source checkpoint {source} or data {YAML}')
        # Use the exact 0/90/180/270 rotation policy from tune_v2.py. With
        # square inputs, quarter turns preserve the annotated rectangles.
        model = YOLO(source)
        model.train(trainer=QuarterTurnTrainer, data=str(YAML), project=str(RUNS),
                    name=args.name, exist_ok=False, device=args.device, workers=2, seed=42,
                    imgsz=1536, multi_scale=0.0, batch=args.batch, epochs=args.epochs,
                    patience=5, amp=True, optimizer='AdamW', lr0=0.00015, lrf=0.1,
                    warmup_epochs=1, warmup_bias_lr=0.00015, degrees=0, flipud=0,
                    fliplr=0, translate=0.05, scale=0.25, mosaic=0.15,
                    close_mosaic=min(4, args.epochs//3), plots=True)
    print('Selected on validation:', model.trainer.best, flush=True)


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    with keep_awake():
        main()
