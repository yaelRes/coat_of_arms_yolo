"""Prepare YOLO data from read-only extracted collections or legacy archives."""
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
from pathlib import Path, PurePosixPath, PureWindowsPath

import prepare

DATA = Path(os.environ.get("DATA_DIR", "/data"))
ALIASES = {f"commons_{key}_partly": f"commons_{key}" for key in ("listed", "stained_glass")}
COLLECTIONS = {
    "armorial_bellenville", "armorial_de_berry", "cleveland_medieval",
    "commons_ecclesiastical_glass", "commons_in_situ", "commons_listed",
    "commons_stained_glass", "met_cloisters", "wikimedia", *ALIASES,
}


def extracted_view(source, root):
    """Make a temporary, normalized view. Only the final split copies image bytes."""
    def fail(error):
        raise error

    source = source.resolve(strict=True)
    print("Reading extracted collections from", source, flush=True)
    # Some unzip programs create a directory per archive, including one
    # archive that contains BOTH listed and stained-glass collections.
    for parent in (source, source / "symbols"):
        if not parent.is_dir() or parent.is_symlink():
            continue
        for collection in sorted(parent.iterdir()):
            if collection.name not in COLLECTIONS or collection.is_symlink():
                continue
            for path, dirs, names in os.walk(collection, onerror=fail):
                here = Path(path)
                marker = "symbols" in dirs and not (here / "symbols").is_symlink()
                dirs[:] = [d for d in dirs if d not in ("symbols", "__MACOSX") and not d.startswith(".")]
                parts = here.relative_to(parent).parts
                if len(parts) > 1 and parts[1] in COLLECTIONS:
                    parts = parts[1:]
                name_root = ALIASES.get(parts[0], parts[0])
                if name_root in ("commons_listed", "commons_stained_glass") and not marker:
                    continue
                dest = root / name_root
                dest = dest.joinpath(*parts[1:])
                for name in names:
                    if not Path(name).match("*bounding_boxes_edit*.json") or name.startswith("._"):
                        continue
                    if (here / name).is_symlink():
                        raise ValueError(f"Expected a regular annotation file: {here/name}")
                    dest.mkdir(exist_ok=True, parents=True)
                    if marker:
                        (dest / "symbols").mkdir(exist_ok=True)
                    link = dest / name
                    if link.exists():
                        raise ValueError(f"Duplicate extracted collection at {here}. Mount only one copy.")
                    link.symlink_to(here / name)

    files = prepare.reviewed_files(root)
    if not files:
        raise ValueError("No reviewed annotations found. Mount the directory containing the extracted "
                         "collections with their originals and edited JSON files. Check source permissions.")
    fingerprint = hashlib.sha256()
    for link in files:
        original = link.readlink()
        contents = original.read_bytes()
        fingerprint.update(str(original.relative_to(source)).encode())
        fingerprint.update(hashlib.sha256(contents).digest())
        for key in sorted(json.loads(contents)):
            name = PureWindowsPath(key).name
            photo = original.parent / name
            if photo.is_symlink() or not photo.is_file():
                raise ValueError(f"Expected the original photo beside {original}: {photo}")
            info = photo.stat()
            fingerprint.update(f"{info.st_size}:{info.st_mtime_ns}\n".encode())
            target = link.parent / name
            if not target.exists():
                target.symlink_to(photo)
            elif target.readlink() != photo:
                raise ValueError(f"Conflicting inputs for {target.name}")
    return fingerprint.hexdigest()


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


def build(data=DATA, folder="", archives=None, source=None):
    data.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-",dir=data) as tmp:
        src, dest=Path(tmp)/"symbols",Path(tmp)/"dataset"
        if source is not None:
            signature = extracted_view(Path(source), src)
            return prepare_dataset(data, src, dest, "", [], signature)
        return prepare_dataset(data, src, dest, folder, archives, None)


def prepare_dataset(data, src, dest, folder, archives, signature):
    result=data/"dataset"
    marker=result/"snapshot.json"
    if marker.is_file():
        meta=json.loads(marker.read_text())
        if meta.get("extracted") != signature:
            raise ValueError("Source or annotations changed. Use a fresh Compose project with "
                             "docker compose -p coa-new up -d --build to preserve previous runs.")
        if folder and meta["folder"] != hashlib.sha256(folder.encode()).hexdigest():
            raise ValueError("This data directory already belongs to a different source. Set DATA_DIR to a fresh directory.")
        print("Reusing prepared dataset",meta["images"],meta["boxes"])
        return result
    if result.exists():
        raise ValueError(f"{result} exists without a completion marker. Use a new DATA_DIR.")
    if signature is None:
        if archives is None:
            archives = download(folder,data/"archives") if folder else sorted((data/"archives").glob("*.zip"))
        if not archives:
            raise ValueError("Set DRIVE_FOLDER or place your ZIPs in DATA_DIR/archives.")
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
    meta=dict(extracted=signature,images=images,boxes=boxes,reviewed=dict(reviewed),archives=[a.name for a in archives],
              folder=hashlib.sha256(folder.encode()).hexdigest(),
              manifest=hashlib.sha256((dest/"manifest.csv").read_bytes()).hexdigest())
    (dest/"snapshot.json").write_text(json.dumps(meta,indent=2))
    dest.rename(result)
    return result
