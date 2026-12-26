# Train on one NVIDIA A100 with Docker

Run these commands on the Linux GPU host, inside a GPU allocation if your institution uses a scheduler. The host needs Git, Docker Engine, an NVIDIA driver, and the NVIDIA Container Toolkit configured for Docker. The image supplies PyTorch and the CUDA runtime. Test with [NVIDIA's GPU container check](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html) if Docker cannot find the GPU.

## Start a run

In a fresh clone, from the repository root, set the shared Drive folder and two writable **host** paths. A folder ID or a Google Drive folder URL works. For shared storage, set the two variables to directories the Docker host can already access. No Drive account or SSH credentials are placed in the image.

```bash
export DRIVE_FOLDER='REPLACE_WITH_SHARED_FOLDER_ID_OR_URL'
export DATA_DIR="$HOME/coa-data"
export RESULTS_DIR="$HOME/coa-results"
mkdir -p "$DATA_DIR" "$RESULTS_DIR"
nohup bash server/run.sh all > "$RESULTS_DIR/job.log" 2>&1 < /dev/null &
echo "Launcher PID $!"
tail -f "$RESULTS_DIR/job.log"
```

Ctrl+C stops following the log. The launcher continues under nohup. If the host runs jobs under a scheduler, run `bash server/run.sh all` in the foreground of the job script instead. For an existing checkout, update it with `git pull --ff-only` before starting.

The default image uses PyTorch 2.11 with CUDA 12.8. The Docker build downloads dependencies and verifies the SHA-256 hashes of the three official [YOLO26](https://docs.ultralytics.com/models/yolo26/) starting models. Allow space for Docker image layers and build cache, plus at least 15 GB of free data and results space for the original collections.

## What happens

1. Build the image and verify that CUDA can allocate memory inside Docker.
2. Download ZIP files via gdown **inside the container**. The shared folder must allow downloads. Only this stage and the build need network access.
3. Normalize the two partially reviewed collection names, keep reviewed originals and edited JSON annotations, filter empty labels and duplicates, and create the seeded train, validation and test splits. The `symbols` folders are review markers for the listed and stained-glass collections. Crops do not enter training.
4. Train YOLO26n for one epoch at 320 pixels on a tiny sample to catch configuration issues. Its results are separate from the experiment.
5. Train YOLO26m then YOLO26l sequentially on the same split using 1536 × 1536 inputs, a starting batch size of 4, mixed precision, and up to 100 epochs per model. Early stopping patience is 15. Half the batches stay upright on average. The rest rotate 90°, 180° or 270°, with the boxes rotated to match. Mirroring is disabled to preserve heraldic direction.
6. Select the candidate with the higher validation mAP50–95 and evaluate only that candidate on the test split. The summary includes precision, recall, mAP50, mAP50–95, recall for boxes covering at most 1% of the image, and rotation diagnostics. The latter use confidence 0.25 and one-to-one IoU matching at 0.50. The winner is the best of the candidates tested for this metric. The original YOLOv8 checkpoints are unchanged.

## Persistent files

| Host path | Contents |
| --- | --- |
| `$DATA_DIR/archives/` | ZIP downloads reused on restart |
| `$DATA_DIR/dataset/snapshot.json` | Reviewed collection counts, split sizes and manifest hash |
| `$DATA_DIR/dataset/` | Images, labels, manifest and generated data.yaml for the container |
| `$RESULTS_DIR/a100/best.pt` | Selected weights |
| `$RESULTS_DIR/a100/summary.json` | Selection and test metrics |
| `$RESULTS_DIR/a100/yolo26m/`, `$RESULTS_DIR/a100/yolo26l/` | Training curves in results.csv and best/last weights per run |
| `$RESULTS_DIR/a100-smoke/` | One-epoch system test only |

The directories mount as `/data` and `/results` inside Docker. Files belong to the host account running the launcher. Keep both locations private. The generated dataset includes copies of the source photographs. For network storage that does not support POSIX locks, use a local scratch disk with persistent backups.

## Restart or customize

Re-run the same command and environment after an interruption. The launcher reuses the prepared dataset and completed stages. An interrupted candidate resumes from its most recent usable `last.pt`. Job settings are checked against `plan.json`. Never run a second copy against the same output folder concurrently.

To refresh changed Drive contents, choose a **fresh DATA_DIR and RUN_NAME**. To use an existing download, put the original ZIP files directly in `$DATA_DIR/archives/` and unset `DRIVE_FOLDER`. For a quota error, finish downloading the ZIPs manually and use this route.

Each stage can also be run separately, in order.

```bash
bash server/run.sh build
bash server/run.sh check
bash server/run.sh prepare
bash server/run.sh smoke
bash server/run.sh train
```

To try a different configuration after preparing the data, choose a new name. Use a smaller batch if the GPU runs out of memory.

```bash
RUN_NAME=medium-1280 MODELS=yolo26m IMGSZ=1280 BATCH=4 EPOCHS=100 bash server/run.sh train
RUN_NAME=both-b2 BATCH=2 bash server/run.sh train
```

Other settings include `GPU_ID=0`, `WORKERS=4`, and `SHM_SIZE=8g`. For CPU-only verification set `RUNTIME=cpu` for the build, prepare and smoke commands. The full experiment requires a CUDA GPU.
