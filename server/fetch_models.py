"""Cache official starting weights during the build. No internet is needed to train."""
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

ASSETS = {
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26l.pt": "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
}


def fetch(folder):
    for name, digest in ASSETS.items():
        url = f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=120) as source:
                    raw = source.read()
                if hashlib.sha256(raw).hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {name}")
                (folder / name).write_bytes(raw)
                print("Verified", name, flush=True)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(3)


if __name__ == "__main__":
    fetch(Path.cwd())
