"""Short second phase for V2 or, with --v1, the original V1 model. Rotate a training batch by exact quarter turns.
The validation and test images keep their original orientation during training.
"""
import argparse
import random
from coat import keep_awake
from v2 import RUNS, YAML
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


def rotate_batch(batch, k):
    if k == 0:
        return batch
    assert batch['img'].shape[-1] == batch['img'].shape[-2]
    batch['img'] = torch.rot90(batch['img'], k, dims=(-2,-1)).contiguous()
    # Ultralytics uses normalized (cx,cy,w,h) targets during training.
    boxes = batch['bboxes']
    for _ in range(k):
        x,y,w,h = boxes.unbind(-1)
        boxes = torch.stack([y, 1-x, h, w], dim=-1)
    batch['bboxes'] = boxes
    return batch


class QuarterTurnTrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        return rotate_batch(batch, random.choice((0, 0, 0, 1, 2, 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", action="store_true")
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    args = parser.parse_args()
    first = args.v1
    src, name = ('coat','coat_v1_tuned') if first else ('coat_v2','coat_v2_tuned')
    if (RUNS/name).exists():
        raise SystemExit('A tuned run already exists.')
    source = RUNS / src / 'weights/best.pt'
    if not source.is_file() or not YAML.is_file():
        raise SystemExit(f'Training requires both {source} and {YAML}.')
    model = YOLO(source)
    model.train(trainer=QuarterTurnTrainer, data=str(YAML), project=str(RUNS),
                name=name, epochs=12, batch=4 if first else 2, imgsz=960 if first else 1280, device=args.device,
                workers=2, seed=42, patience=6, optimizer='AdamW', lr0=.00015,
                lrf=.1, warmup_epochs=1, warmup_bias_lr=.00015,
                multi_scale=.1, degrees=0, flipud=0, fliplr=0, scale=.25,
                translate=.05, mosaic=.15, close_mosaic=4, amp=True, plots=True)
    print('Best tuned checkpoint',model.trainer.best)


if __name__=='__main__':
    with keep_awake():
        main()
