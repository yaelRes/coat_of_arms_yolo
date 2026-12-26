"""Download a public Drive folder and turn the reviewed source ZIPs into YOLO data."""
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import prepare

DATA = Path(os.environ.get("DATA_DIR", "/data"))
ALIASES = {f"commons_{key}_partly": f"commons_{key}" for key in ("listed", "stained_glass")}


def download(folder, dest):
    import gdown
    match = re.fullmatch(r"(?:https://drive\.google\.com/(?:drive/(?:u/\d+/)?)?folders/)?([\w-]{10,})/?(?:\?.*)?", folder.strip())
    if not match:
        raise ValueError("Set DRIVE_FOLDER to the shared Google Drive folder URL or ID.")
    dest.mkdir(parents=True, exist_ok=True)
    entries = gdown.download_folder(id=match[1], skip_download=True, quiet=True,
                                    use_cookies=False, timeout=60)
    files = [f for f in entries if f.path.lower().endswith(".zip")]
    if not files:
        raise ValueError("No ZIPs visible in the shared Drive folder. Check link access.")
    seen = set()
    for entry in files:
        name = Path(entry.path).name
        if not re.fullmatch(r"[\w. -]+\.zip",name,re.I) or name in seen:
            raise ValueError(f"Invalid or duplicate archive name: {name!r}")
        seen.add(name)
        target = dest/name
        if target.is_file():
            if not zipfile.is_zipfile(target):
                raise ValueError(f"{target} is not a ZIP. Move it aside and retry.")
            print("Reusing", name)
            continue
        print("Downloading", name, flush=True)
        partial = dest/(name+".partial")
        gdown.download(id=entry.id, output=str(partial), resume=True, quiet=True,
                       timeout=(30,180), retries=3, use_cookies=False)
        if not zipfile.is_zipfile(partial):
            raise ValueError(f"{name} returned no usable ZIP. Check Drive sharing and quota.")
        partial.replace(target)
    return [dest/n for n in sorted(seen)]


def unpack(archives, root):
    """Read only source images and edited annotations. Crops serve as review markers."""
    total = 0
    for archive in archives:
        print("Reading", archive.name)
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                rel = PurePosixPath(item.filename.replace("\\","/"))
                if not rel.parts or rel.parts[0] == "__MACOSX":
                    continue
                if rel.is_absolute() or ".." in rel.parts or ":" in str(rel) or stat.S_ISLNK(item.external_attr >> 16):
                    raise ValueError(f"Unsafe ZIP entry: {item.filename}")
                parts = list(rel.parts)
                parts[0] = ALIASES.get(parts[0],parts[0])
                if "symbols" in parts[1:]:
                    root.joinpath(*parts[:parts.index("symbols",1)+1]).mkdir(parents=True,exist_ok=True)
                    continue
                if item.is_dir():
                    continue
                if not rel.match("*bounding_boxes_edit*.json"):
                    # Several reviewed originals have a truncated name, even a missing extension.
                    with z.open(item) as stream:
                        if not stream.read(8).startswith((b"\xff\xd8\xff",b"\x89PNG\r\n\x1a\n")):
                            continue
                total += item.file_size
                if item.file_size > 512*1024**2 or total > 50*1024**3:
                    raise ValueError("Unexpected ZIP expansion size. Inspect the input before continuing.")
                file = root.joinpath(*parts)
                file.parent.mkdir(exist_ok=True,parents=True)
                with z.open(item) as src, file.open("xb") as out:
                    shutil.copyfileobj(src,out,1024*1024)


def build(data=DATA, folder="", archives=None):
    data.mkdir(exist_ok=True,parents=True)
    result=data/"dataset"
    marker=result/"snapshot.json"
    if marker.is_file():
        meta=json.loads(marker.read_text())
        if folder and meta["folder"] != hashlib.sha256(folder.encode()).hexdigest():
            raise ValueError("This data directory already belongs to a different source. Set DATA_DIR to a fresh directory.")
        print("Reusing prepared dataset",meta["images"],meta["boxes"])
        return result
    if result.exists():
        raise ValueError(f"{result} exists without a completion marker. Use a new DATA_DIR.")
    if archives is None:
        archives = download(folder,data/"archives") if folder else sorted((data/"archives").glob("*.zip"))
    if not archives:
        raise ValueError("Set DRIVE_FOLDER or place your ZIPs in DATA_DIR/archives.")
    with tempfile.TemporaryDirectory(prefix=".prepare-",dir=data) as tmp:
        src, dest=Path(tmp)/"symbols",Path(tmp)/"dataset"
        unpack(archives,src)
        reviewed=Counter(p.relative_to(src).parts[0] for p in prepare.reviewed_files(src))
        print("Reviewed annotation files by collection:",dict(reviewed))
        prepare.prepare(src,dest,False)
        with (dest/"manifest.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            for key in ("source","annotation","duplicate_of"):
                if row[key]:
                    row[key]=Path(row[key]).relative_to(src).as_posix()
        with (dest/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        images,boxes={},{}
        for split in ("train","val","test"):
            chosen=[r for r in rows if r["split"]==split]
            images[split]=len(chosen)
            boxes[split]=sum(int(r["boxes"]) for r in chosen)
            if not boxes[split]:
                raise ValueError(f"No positive labels for {split}. Check the annotation files.")
        (dest/"data.yaml").write_text(f"path: {json.dumps(str(result))}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: [coat_of_arms]\n")
        meta=dict(images=images,boxes=boxes,reviewed=dict(reviewed),archives=[a.name for a in archives],
                  folder=hashlib.sha256(folder.encode()).hexdigest(),
                  manifest=hashlib.sha256((dest/"manifest.csv").read_bytes()).hexdigest())
        (dest/"snapshot.json").write_text(json.dumps(meta,indent=2))
        dest.rename(result)
    return result
