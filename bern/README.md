# Local prediction and review

Run these commands from the repository root. Place the original JPEG or PNG photographs directly in `inputs/Bern/`. The default detector uses `runs/coat/weights/best.pt` if present, then falls back to the packaged `weights/coat/best.pt`.

```sh
python -m bern.detect
python -m bern.view
```

Open `runs/bern/annotations.html` to inspect, draw or remove boxes. Download the corrected JSON before closing the viewer. The file maps image names to lists of boxes in original pixel coordinates, ordered left, top, right, bottom. An empty list means the detector found nothing or the reviewer removed every prediction.

Use `--source DIRECTORY` with both commands to review another folder. Give repeated runs a fresh `--out` path. The HTML templates contain no photographs. **Generated HTML embeds the local photographs**, so keep the generated pages out of version control.

## Compare two checkpoints

After the first run, predict on the same folder with another checkpoint and compare the two JSON files.

```sh
python -m bern.detect --weights weights/coat_v2_1536/best.pt --imgsz 1536 --out runs/bern/v2_1536.json
python -m bern.view runs/bern/predictions.json runs/bern/v2_1536.json
```

Open `runs/bern/comparison.html` to switch between predictions. Only files shared by every input are shown. Prediction counts alone do not measure accuracy.

## Centered circular windows

For a closely cropped, centered window with similarly sized shields around its rim, try the specialized detector on a photograph already in the first run.

```sh
python round_window.py inputs/Bern/window.jpg
python -m bern.view runs/bern/predictions.json runs/bern/round_window.json --out runs/bern/window.html
```

Replace `window.jpg` with the actual filename. This experiment runs 24 angles at six input sizes and filters candidates by position and size. Its settings were tuned on a single Bern window. Check the results manually before using them on other layouts.
