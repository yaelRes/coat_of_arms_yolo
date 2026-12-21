# Coat of arms detection with YOLO

This repository contains the code for a single-class detector of coats of arms in stained glass, armorials and other historical photographs. It includes two YOLOv8 training pipelines, rotation augmentation, high-resolution fine-tuning, evaluation, and local annotation tools.

**Code only.** Supply the source photographs, annotations and weights locally. The repository excludes datasets, checkpoints, generated images, experiment logs and rendered reports. The HTML templates contain no photographs. Running the viewers locally produces pages with embedded photographs.

## Environment

The training experiments used Python 3.12 and a CUDA-enabled PyTorch environment. The dependency list records the CUDA 12.8 setup. For a different platform, choose compatible PyTorch and torchvision builds and install the remaining packages.

```sh
python -m venv .venv
# Activate .venv using your shell, then install the dependencies.
python -m pip install -r requirements.txt
```

The training scripts default to GPU 0. Use `--device cpu` for a CPU-only run. The Windows launchers use the repository's local `.venv` if present, otherwise they use Python on PATH.

## Predict on a new image

For inference alone, supply a locally trained checkpoint. For example, to run the quarter-turn V1 checkpoint at its training resolution, use

```sh
python coat.py predict --weights runs/coat_v1_tuned/weights/best.pt --source inputs/example.jpg --imgsz 960 --conf 0.25
```

A directory is also a valid source. YOLO saves annotated copies and text predictions under `runs/`. On Windows, drop a photo or folder onto `Predict_QuarterTurns.cmd` for V1 or `Predict_V2_1536.cmd` for high-resolution V2. The quarter-turn launchers use weights trained with rotated examples. Each prediction is a single pass.

## Prepare the data

Keep each original photograph beside its edited JSON file under `inputs/symbols/<collection>/`. The converter accepts filenames matching `*bounding_boxes_edit*.json`. Keys identify the original photos and each box uses pixel coordinates in left, top, right, bottom order. An example of the input structure is

```json
{"example.jpg": [{"bbox": [12, 30, 120, 170]}]}
```

For `commons_stained_glass`, a region must have a `symbols/` subdirectory beside its edited JSON. For `commons_listed`, only folders with that same review marker qualify, and the crop subtrees are skipped. The review markers select original images for training.

```sh
python prepare.py --source inputs/symbols --out dataset
```

This creates `dataset/data.yaml`, normalized labels for class 0 (`coat_of_arms`), a manifest, a preview and train/validation/test splits. Exact duplicate images are removed before splitting. Empty labels are excluded unless you supply `--include-empty` after reviewing negatives. The converter requires a fresh output directory. Keep generated data local. Regenerate the YAML path when moving the dataset.

## Train

Place the matching pretrained Ultralytics YOLOv8n and YOLOv8s weights in `pretrained/yolov8n.pt` and `pretrained/yolov8s.pt`. The V2 script checks the original starting checkpoint's SHA-256. Model downloads during training are disabled.

Run the stages in order within each model family. The two families are independent.

| Stage | Command | Input size | Batch | Maximum epochs | Run directory under `runs/` |
| --- | --- | ---: | ---: | ---: | --- |
| V1 | `python coat.py train` | 960 | 4 | 60 | `coat` |
| V1 quarter turns | `python tune_v2.py --v1` | 960 | 4 | 12 | `coat_v1_tuned` |
| V2 | `python v2.py train` | 1280 | 2 | 100 | `coat_v2` |
| V2 quarter turns | `python tune_v2.py` | 1280 | 2 | 12 | `coat_v2_tuned` |
| V2 high resolution | `python train_v2_1536.py` | 1536 | 4 | 12 | `coat_v2_1536` |

Each fine-tuning stage reads the preceding stage's `weights/best.pt`. The original V2 stage applies random rotations up to 180° in either direction. The quarter-turn trainer instead leaves half of training batches upright on average and rotates the rest by 90°, 180° or 270°, updating the box coordinates. Validation stays upright. The final stage fixes the input size at 1536.

## Evaluate

Run from the repository root after training the relevant models.

```sh
python coat.py test --weights runs/coat_v1_tuned/weights/best.pt --imgsz 960 --batch 2
python evaluate_rotations.py
python eval_v2_1536.py
python report_v2_1536.py
```

- `evaluate_rotations.py` evaluates the V1 and V2 base checkpoints plus available quarter-turn checkpoints at 960 and 1280.
- `eval_v2_1536.py` compares tuned V1 at 960 and the two tuned V2 checkpoints at 1280 and 1536. It writes summary and rotation CSVs plus local predictions to `v2_1536_eval/`.
- `report_v2_1536.py` uses the default output directory, dataset manifest and high-resolution training log to generate an interactive Hebrew comparison. Keep the generated HTML private if the images are private.

The standard metrics come from Ultralytics. The separate rotation and small-object diagnostics use confidence 0.25, NMS IoU 0.70 and one-to-one matching at IoU 0.50. Small boxes cover at most 1% of the photo area. Rotated copies of the same photo are repeated observations.

The optional Bern diagnostic uses the original 960×960 museum window and 28 approximate reference boxes in a local JSON array of pixel rectangles. Supply `--bern inputs/Bern/window.jpg --ref inputs/Bern/ref.json` to `eval_v2_1536.py` to include it. For local review, corrections and circular-window inference see [the Bern tools](bern/README.md).
