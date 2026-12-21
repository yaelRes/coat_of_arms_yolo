"""Matched single-pass rotation checks on the held-out split. No images written."""
from pathlib import Path
import csv
import argparse
import numpy as np
import cv2
import coat
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


def overlap(a,b):
    left,top=np.maximum(a[:2],b[:2])
    right,bottom=np.minimum(a[2:],b[2:])
    area=max(0,right-left)*max(0,bottom-top)
    area1=(a[2]-a[0])*(a[3]-a[1])
    area2=(b[2]-b[0])*(b[3]-b[1])
    return area/(area1+area2-area+1e-10)


def matches(pred, target):
    # Highest confidence first. Each annotation can be matched at most once.
    used=set()
    for box in pred:
        score,j=max(((overlap(box,gt),j) for j,gt in enumerate(target) if j not in used),default=(0,-1))
        if score>=.5:
            used.add(j)
    return len(used)


def read_image(photo):
    img=cv2.imdecode(np.fromfile(photo,dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot decode {photo}")
    h,w=img.shape[:2]
    labels=(ROOT/'dataset/labels/test'/(photo.stem+'.txt')).read_text().splitlines()
    boxes=[]
    for line in labels:
        c,x,y,b,d=map(float,line.split())
        assert c==0
        boxes.append([(x-b/2)*w,(y-d/2)*h,(x+b/2)*w,(y+d/2)*h])
    return img,np.asarray(boxes).reshape(-1,4)


def turn(boxes, width):
    # np.rot90 rotates counterclockwise. Pixel edges map (x,y) to (y,width-x).
    return np.column_stack((boxes[:,1],width-boxes[:,2],boxes[:,3],width-boxes[:,0]))


def test_photos():
    folder = ROOT / 'dataset/images/test'
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not photos:
        raise ValueError(f"No test photographs in {folder}")
    return photos


def evaluate(version,run,size,device='0'):
    model=YOLO(ROOT/'runs'/run/'weights/best.pt')
    counts=np.zeros((4,3),dtype=int)
    photos=test_photos()
    for p in photos:
        im,boxes=read_image(p)
        for k in range(4):
            res=model.predict(im,conf=.25,iou=.7,imgsz=size,device=device,
                              verbose=False,augment=False,save=False)[0]
            b=res.boxes.data.cpu().numpy()
            pred=b[np.argsort(-b[:,4]),:4]
            counts[k]+=[matches(pred,boxes),len(pred),len(boxes)]
            boxes=turn(boxes,im.shape[1])
            im=np.ascontiguousarray(np.rot90(im))
    if counts[0,2] == 0 or not (counts[:,2]==counts[0,2]).all():
        raise ValueError("Expected a nonempty and consistent set of rotation targets")
    for angle,(tp,n,total) in zip(['0','90','180','270','90+180+270'],[*counts,counts[1:].sum(axis=0)]):
        row=dict(model=version,pixels=size,rotation_ccw=angle,matched=int(tp),
                 extra=int(n-tp),missed=int(total-tp),targets=int(total),
                 precision=round(tp/max(n,1),5),recall=round(tp/total,5))
        print(row,flush=True)
        yield row


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1-tuned-only', action='store_true')
    parser.add_argument('--device', default='0', help='GPU index or cpu')
    args = parser.parse_args()
    extra = args.v1_tuned_only
    with (ROOT/'rotation_comparison.csv').open('a' if extra else 'w',newline='',encoding='utf-8') as f:
        writer=None
        versions=[('V1','coat'),('V2','coat_v2')]
        if (ROOT/'runs/coat_v2_tuned/weights/best.pt').is_file():
            versions.append(('V2_tuned','coat_v2_tuned'))
        if (ROOT/'runs/coat_v1_tuned/weights/best.pt').is_file():
            versions.append(('V1_tuned','coat_v1_tuned'))
        if extra:
            versions=[('V1_tuned','coat_v1_tuned')]
        for version,run in versions:
            for size in [960,1280]:
                for row in evaluate(version,run,size,args.device):
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        if not f.tell():
                            writer.writeheader()
                    writer.writerow(row)
                    f.flush()
