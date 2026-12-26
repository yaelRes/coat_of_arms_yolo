"""Convert edited coat-of-arms JSON annotations into a separate YOLO dataset."""
import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict, Counter
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "inputs" / "symbols"


def convert(box, w, h):
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"Invalid box {box} for {w} x {h}")
    values = ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
    return "0 " + " ".join(f"{v:.9f}" for v in values)


def reviewed_files(src):
    files = []

    # Match the original Windows order on Linux before the seeded shuffle.
    for f in sorted(src.rglob("*bounding_boxes_edit*.json"),
                    key=lambda p: tuple(s.lower() for s in p.relative_to(src).parts)):
        parts = f.relative_to(src).parts
        if parts[0].casefold() == "commons_listed":
            # Check the directory holding the originals, never the crop tree.
            if (any(name.casefold() == "symbols" for name in parts[1:-1])
                    or not (f.parent/"symbols").is_dir()):
                print("Skipping unreviewed folder:", f.parent)
                continue
        if parts[0].casefold() == "commons_stained_glass":
            # Only regional JSONs with a review marker directly beside them qualify.
            if len(parts) != 3 or not (f.parent/"symbols").is_dir():
                print("Skipping unconfirmed folder:", f.parent.name)
                continue
        files.append(f)
    return files


def prepare(src, out, negatives):
    files = reviewed_files(src)
    if not files:
        raise SystemExit(f"No edited annotations under {src}")
    if out.exists():
        raise SystemExit(f"Already exists: {out}. Choose a fresh --out directory.")
    groups = defaultdict(list)
    seen = {}
    rows = []
    for f in files:
        items = json.loads(f.read_text(encoding="utf-8-sig"))
        collection = f.relative_to(src).parts[0]
        for key, objects in sorted(items.items()):
            # Several JSONs have old absolute paths. Each original is beside its JSON.
            photo = f.parent / PureWindowsPath(key).name
            boxes = [o["bbox"] for o in objects]
            digest = hashlib.sha256(photo.read_bytes()).hexdigest()
            with Image.open(photo) as im:
                if im.format not in ("JPEG", "MPO", "PNG") or im.getexif().get(274, 1) not in (0, 1):
                    raise ValueError(f"Review format or rotation: {photo}")
                ext = ".png" if im.format == "PNG" else ".jpg"
                w, h = im.size
            labels = [convert(box, w, h) for box in boxes]
            row = dict(source=str(photo), annotation=str(f), boxes=len(boxes),
                       sha256=digest, split="", image="", duplicate_of="")
            rows.append(row)
            if not boxes and not negatives:
                row["split"] = "empty_excluded"
                continue
            if digest in seen:
                if seen[digest]["boxes"] != len(boxes):
                    raise ValueError(f"Conflicting counts for identical image: {photo}")
                row.update(split="duplicate", duplicate_of=seen[digest]["source"])
                continue
            seen[digest] = row
            groups[collection, bool(boxes)].append((row, ext, labels, boxes))
    out.mkdir(parents=True)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (out/kind/split).mkdir(parents=True)
    rng = random.Random(42)
    preview = []
    # Append commons_listed so its shuffle cannot alter the original eight splits.
    for collection, positive in sorted(groups, key=lambda k: (k[0] == "commons_listed", k)):
        items = groups[collection, positive]
        rng.shuffle(items)
        n = round(len(items) * .1)
        for i, (row, ext, labels, boxes) in enumerate(items):
            split = "val" if i < n else "test" if i < 2*n else "train"
            stem = collection + "_" + row["sha256"][:20]
            dest = out/"images"/split/(stem+ext)
            shutil.copyfile(row["source"], dest)
            (out/"labels"/split/(stem+".txt")).write_text(
                "".join(line+"\n" for line in labels), encoding="ascii")
            row.update(split=split, image=dest.relative_to(out).as_posix())
            if positive and i == 2*n:
                preview.append((collection, dest, boxes))
    with (out/"manifest.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sheet = Image.new("RGB", (960, 394*((len(preview)+1)//2)), "#172332")
    draw = ImageDraw.Draw(sheet)
    for i, (name, path, boxes) in enumerate(preview):
        with Image.open(path) as img:
            w, h = img.size
            img.thumbnail((464, 350))
            x, y = (i%2)*480, (i//2)*394
            draw.text((x+10,y+7), f"{name}  /  {len(boxes)} boxes", fill="white")
            x += (480-img.width)//2
            y += 30 + (350-img.height)//2
            sheet.paste(img, (x, y))
            for l,t,r,b in boxes:
                draw.rectangle((x+l*img.width/w,y+t*img.height/h,x+r*img.width/w,y+b*img.height/h),
                               outline="#00ff82", width=2)
    sheet.save(out/"preview.jpg", quality=93)
    (out/"data.yaml").write_text(
        f"path: {json.dumps(out.resolve().as_posix())}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: coat_of_arms\n", encoding="utf-8")
    print(len(files), "annotation files,", len(rows), "records")
    for split, count in Counter(row["split"] for row in rows).items():
        print(split, count, "images,", sum(row["boxes"] for row in rows if row["split"] == split), "boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=HERE/"dataset")
    parser.add_argument("--include-empty", action="store_true",
                        help="Use only if all empty entries have been reviewed as negatives.")
    args = parser.parse_args()
    prepare(args.source, args.out, args.include_empty)
