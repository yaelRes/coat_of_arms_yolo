"""Single-GPU YOLO training with independent checkpoints and persistent outputs."""
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import os
import shutil
from pathlib import Path

from server.data import DATA, build

RESULTS = Path(os.environ.get("RESULTS_DIR", "/results"))
MODELS = Path("/opt/models")


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def device_info(cpu=False):
    import torch
    if cpu:
        torch.set_num_threads(2)
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA device. Check Docker --gpus and NVIDIA Container Toolkit.")
    props = torch.cuda.get_device_properties(0)
    print(f"GPU {props.name}, {props.total_memory/2**30:.1f} GiB, torch {torch.__version__}, CUDA {torch.version.cuda}")
    torch.zeros(1,device="cuda:0").add_(1)
    return "0"


def fit(name, args, run, device):
    import torch
    from tune_v2 import QuarterTurnTrainer
    from ultralytics import YOLO
    folder = run/name
    best = folder/"weights/best.pt"
    last = folder/"weights/last.pt"
    done = run/f"{name}.json"
    if done.exists() and best.is_file():
        print("Already completed", name)
        return json.loads(done.read_text())
    if last.is_file():
        # Ultralytics strips optimizer state when finalizing a completed run.
        meta = torch.load(last, map_location="cpu", weights_only=False)
        completed = meta["epoch"] == -1 and meta["optimizer"] is None
        del meta
        if not completed:
            print("Resuming", name)
            YOLO(last).train(trainer=QuarterTurnTrainer, resume=True, device=device)
    else:
        if folder.exists() and (folder/"results.csv").exists():
            raise RuntimeError(f"Missing checkpoint in {folder}. Start with a fresh RUN_NAME.")
        kwargs = dict(trainer=QuarterTurnTrainer, data=str(DATA/"dataset/data.yaml"),
                      project=str(run), name=name, exist_ok=True, device=device, seed=42,
                      imgsz=args.imgsz, batch=args.batch, workers=args.workers, epochs=args.epochs,
                      patience=15, amp=device!="cpu", cache=False, plots=False, save=True,
                      fliplr=0, flipud=0, degrees=0, scale=.25, translate=.05,
                      mosaic=.15 if not args.smoke else 0, close_mosaic=min(10,args.epochs//4),
                      fraction=1 if not args.smoke else min(1,12/args.ntrain))
        YOLO(MODELS/(name+".pt")).train(**kwargs)
    if not best.is_file():
        raise RuntimeError(f"No best.pt in {folder}")
    with (folder/"results.csv").open() as f:
        rows = list(csv.DictReader(f,skipinitialspace=True))
    row = max(rows,key=lambda r:float(r["metrics/mAP50-95(B)"]))
    summary = dict(model=name, epochs=len(rows), best_epoch=int(row["epoch"]),
                   val_map50_95=float(row["metrics/mAP50-95(B)"]),
                   val_map50=float(row["metrics/mAP50(B)"]),
                   checkpoint=str(best.relative_to(run)))
    write_json(done,summary)
    return summary


def evaluate(best, run, args, device):
    import numpy as np
    import cv2
    from evaluate_rotations import overlap, turn
    from ultralytics import YOLO
    model = YOLO(best)
    root = DATA/"dataset"
    split = "val" if args.smoke else "test"
    val = model.val(data=str(root/"data.yaml"), split=split, batch=min(2,args.batch),
                    imgsz=args.imgsz,device=device,workers=args.workers,project=str(run),
                    name="evaluation",plots=False,exist_ok=True)
    result = dict(split=split,precision=float(val.box.mp),recall=float(val.box.mr),
                  map50=float(val.box.map50),map50_95=float(val.box.map))
    counts = np.zeros((4,3),dtype=int)
    nsmall=found=0
    photos=sorted((root/"images"/split).glob("*"))
    if args.smoke:
        photos=photos[:2]
    for photo in photos:
        im=cv2.imread(str(photo))
        h,w=im.shape[:2]
        targets=[]
        for line in (root/"labels"/split/(photo.stem+".txt")).read_text().splitlines():
            _,x,y,a,b=map(float,line.split())
            targets.append([(x-a/2)*w,(y-b/2)*h,(x+a/2)*w,(y+b/2)*h])
        boxes=np.asarray(targets).reshape(-1,4)
        small={i for i,(l,t,r,b) in enumerate(boxes) if (r-l)*(b-t)<=.01*w*h}
        nsmall+=len(small)
        for k in range(4):
            pred=model.predict(im,device=device,imgsz=args.imgsz,conf=.25,iou=.7,
                               save=False,verbose=False,augment=False)[0].boxes.data.cpu().numpy()
            hits=set()
            for p in pred[np.argsort(-pred[:,4])]:
                ratio,j=max(((overlap(p[:4],b),j) for j,b in enumerate(boxes) if j not in hits),
                            default=(0,-1))
                if ratio>=.5:
                    hits.add(j)
            counts[k]+=[len(hits),len(pred),len(boxes)]
            if not k:
                found+=len(small & hits)
            boxes=turn(boxes,im.shape[1])
            im=np.ascontiguousarray(np.rot90(im))
    result.update(diagnostic_images=len(photos),small_targets=nsmall,small_found=found,
                  small_recall=found/nsmall if nsmall else None)
    result["angles"]={}
    for angle,(tp,n,total) in zip(["0","90","180","270","rotated"],[*counts,counts[1:].sum(axis=0)]):
        result["angles"][angle]=dict(matched=int(tp),extra=int(n-tp),targets=int(total),
                                     recall=float(tp/max(total,1)),precision=float(tp/max(n,1)))
    return result


def train(args):
    import torch
    snapshot = DATA/"dataset/snapshot.json"
    if not snapshot.exists():
        raise RuntimeError("No prepared dataset. Run the prepare command first.")
    info=json.loads(snapshot.read_text())
    args.ntrain=info["images"]["train"]
    if args.smoke:
        args.epochs,args.imgsz,args.batch,args.workers=1,320,2,0
        args.models=["yolo26n"]
    device=device_info(args.cpu)
    run=RESULTS/args.name
    run.mkdir(parents=True,exist_ok=True)
    settings=dict(vars(args),manifest=info["manifest"],version=1)
    config=run/"plan.json"
    if config.exists() and json.loads(config.read_text())!=settings:
        raise ValueError("Run name already used with different settings or data. Use a new RUN_NAME.")
    write_json(config,settings)
    if (run/"summary.json").is_file() and (run/"best.pt").is_file():
        print("Run already completed.",(run/"summary.json").read_text())
        return
    print("Training plan",settings)
    candidates=[]
    for name in args.models:
        candidates.append(fit(name,args,run,device))
        gc.collect()
        if device != "cpu":
            torch.cuda.empty_cache()
    winner=max(candidates,key=lambda x:x["val_map50_95"])
    print("Selected by validation mAP50-95:",winner)
    tmp=run/".best.tmp"
    shutil.copyfile(run/winner["checkpoint"],tmp)
    best=run/"best.pt"
    tmp.replace(best)
    metrics=evaluate(best,run,args,device)
    summary=dict(smoke=args.smoke,candidates=candidates,selected=winner["model"],
                 weights="best.pt",sha256=hashlib.sha256(best.read_bytes()).hexdigest(),
                 evaluation=metrics)
    write_json(run/"summary.json",summary)
    print("Saved",best,summary)


def main():
    import re
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","prepare","smoke","train"])
    p.add_argument("--name",default="a100")
    p.add_argument("--models",nargs="+",choices=["yolo26m","yolo26l"],default=["yolo26m","yolo26l"])
    p.add_argument("--imgsz",type=int,default=1536)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cpu",action="store_true",help="For the CPU smoke test only")
    args=p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.name):
        p.error("Invalid run name.")
    if args.action=="prepare":
        with (DATA/".prepare.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            build(folder=os.environ.get("DRIVE_FOLDER",""), source=os.environ.get("SOURCE_DIR"))
        return
    if args.action=="check":
        device_info(args.cpu)
        return
    args.smoke=args.action=="smoke"
    if args.cpu and not args.smoke:
        p.error("The full experiment requires CUDA.")
    if min(args.batch,args.epochs)<1 or args.imgsz<320 or args.imgsz%32 or args.workers<0:
        p.error("Use a positive batch and epoch count, nonnegative workers and image size divisible by 32.")
    if args.smoke:
        args.name+="-smoke"
    with (RESULTS/(args.name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        train(args)


if __name__=="__main__":
    main()
