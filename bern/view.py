"""Build an offline annotation page for one prediction file or compare several files."""
import argparse
import base64
import json
from pathlib import Path, PureWindowsPath

from PIL import Image

from . import PREDICTIONS, RUNS, SOURCE


def load_predictions(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    result = {}
    for key, boxes in data.items():
        # Older runs used absolute Windows paths. Only read from the local photo directory.
        name = PureWindowsPath(key).name
        if not name or name in result or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Missing, duplicate or unsupported filename in {path}: {name}")
        result[name] = boxes
    return result


def checked_boxes(raw, w, h):
    boxes = []
    for box in raw:
        left, top, right, bottom = box["bbox"]
        score = box.get("confidence")
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError(f"Invalid box {box['bbox']} for {w} by {h} image.")
        if score is not None and not 0 <= score <= 1:
            raise ValueError(f"Invalid confidence {score}")
        boxes.append(dict(bbox=box["bbox"], confidence=score, crop=None))
    return boxes


def render(source, files):
    series = [load_predictions(path) for path in files]
    names = sorted(set.intersection(*(set(s) for s in series)))
    if not names:
        raise ValueError("No photos shared by the supplied prediction files.")
    photos = []
    for name in names:
        path = source / name
        with Image.open(path) as im:
            if im.format not in ("JPEG", "PNG", "MPO"):
                raise ValueError(f"Unsupported image format for {name}")
            w, h = im.size
            mime = "image/png" if im.format == "PNG" else "image/jpeg"
            if im.getexif().get(274, 1) in (5, 6, 7, 8):
                w, h = h, w
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        options = [checked_boxes(s[name], w, h) for s in series]
        item = dict(name=name, path=name, w=w, h=h, src=f"data:{mime};base64,{data}")
        item["boxes"] = options if len(files) > 1 else options[0]
        photos.append(item)
    if len(files) == 1:
        template, marker, payload = "annotations.html.in", "__PHOTOS__", photos
    else:
        template, marker = "compare.html.in", "__DATA__"
        payload = dict(photos=photos, models=[path.stem for path in files])
    html = Path(__file__).with_name(template).read_text(encoding="utf-8")
    return html.replace(marker, json.dumps(payload, allow_nan=False).replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="*", type=Path, default=[PREDICTIONS])
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = args.out or RUNS / ("annotations.html" if len(args.predictions) == 1 else "comparison.html")
    if output.exists() or output.suffix.lower() != ".html":
        parser.error("Choose a new .html output path.")
    try:
        page = render(args.source, args.predictions)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        f.write(page)
    print("Open", output, "in a browser.")


if __name__ == "__main__":
    main()
