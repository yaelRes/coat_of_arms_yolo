# Train on one NVIDIA A100 with Docker

Run these commands on the Linux GPU host, inside a GPU allocation if your institution uses a scheduler. The host needs Git, Docker Engine, an NVIDIA driver, and the NVIDIA Container Toolkit configured for Docker. The image supplies PyTorch and the CUDA runtime. Test with [NVIDIA's GPU container check](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html) if Docker cannot find the GPU.

## Start with Docker Compose

The default setup keeps downloads, training data, logs, and checkpoints in **Docker-managed volumes**. There are no host directory mappings or shell exports. The private run package already contains `server/drive.env`.

For a fresh GitHub clone only, create `server/drive.env` once with the following line. Replace the placeholder with the shared Google Drive folder ID or URL.

```dotenv
DRIVE_FOLDER=REPLACE_WITH_SHARED_FOLDER_ID_OR_URL
```

This file is ignored by Git and excluded from the Docker build. Compose passes it only to the preparation container. Keep it private. If you already have the private ZIP, unpack it on the server and use its included file.

From the directory containing `compose.yaml`, run

```bash
docker compose up -d --build
docker compose logs -f
```

The first command can wait for the download and preparation to finish. You can follow progress from a second terminal with `docker compose logs -f prepare`. Once the trainer starts, training continues in the background. Ctrl+C stops following logs. Use `docker compose ps -a` to check the exit status of each service.

The preparation service has network access. The trainer runs offline, checks GPU 0, performs a small training test, and starts both training runs in order. The Dockerfile sets `DATA_DIR=/data` and `RESULTS_DIR=/results`. Compose defines the model names, training settings and all mounts.

| Docker volume | Inside the container | Contents |
| --- | --- | --- |
| `dataset` | `/data` | Downloaded ZIPs and the prepared dataset |
| `results` | `/results` | Training logs, checkpoints, evaluation and selected model |

After training completes, copy results to the server's current directory if desired. These commands also work with a stopped container.

```bash
docker compose cp trainer:/results/a100/best.pt ./best.pt
docker compose cp trainer:/results/a100/summary.json ./summary.json
```

Run `docker compose up -d --build` again to resume. The default Compose project name is `coa-yolo`. Use a separate project name with `docker compose -p another-name` for a fresh dataset or a separate experiment. Use that same project name for all subsequent commands. Plain `docker compose down` keeps named volumes. **Avoid `docker compose down -v` because it deletes the dataset and trained weights.**

The default image uses PyTorch 2.11 with CUDA 12.8. The Docker build downloads dependencies and verifies the SHA-256 hashes of the three official [YOLO26](https://docs.ultralytics.com/models/yolo26/) starting models. Allow space for Docker image layers and build cache, plus at least 15 GB of free data and results space for the original collections.

## What happens

1. Build the image and check the pretrained model downloads.
2. Download ZIP files via gdown **inside the container**. The shared folder must allow downloads. Only this stage and the build need network access.
3. Normalize the two partially reviewed collection names, keep reviewed originals and edited JSON annotations, filter empty labels and duplicates, and create the seeded train, validation and test splits. The `symbols` folders are review markers for the listed and stained-glass collections. Crops do not enter training.
4. Verify CUDA and train YOLO26n for one epoch at 320 pixels on a tiny sample to catch configuration issues. Its results are separate from the experiment.
5. Train YOLO26m then YOLO26l sequentially on the same split using 1536 × 1536 inputs, a starting batch size of 4, mixed precision, and up to 100 epochs per model. Early stopping patience is 15. Half the batches stay upright on average. The rest rotate 90°, 180° or 270°, with the boxes rotated to match. Mirroring is disabled to preserve heraldic direction.
6. Select the candidate with the higher validation mAP50–95 and evaluate only that candidate on the test split. The summary includes precision, recall, mAP50, mAP50–95, recall for boxes covering at most 1% of the image, and rotation diagnostics. The latter use confidence 0.25 and one-to-one IoU matching at 0.50. The winner is the best of the candidates tested for this metric. The original YOLOv8 checkpoints are unchanged.

## Output locations inside Docker

- `/data/dataset/snapshot.json` records the reviewed collection counts and split sizes.
- `/results/a100/best.pt` and `/results/a100/summary.json` contain the selected detector and test metrics.
- `/results/a100/yolo26m/` and `/results/a100/yolo26l/` each contain a results CSV and their own weights.
- `/results/a100-smoke/` is the preliminary test. Use the main run for predictions.

Change the settings under `trainer.environment` in `compose.yaml` before starting a new experiment. For example, set `BATCH: "2"` if your GPU runs out of memory. Choose a new `RUN_NAME` when changing settings to avoid resuming mismatched checkpoints.

## Optional legacy host storage

For older runs that already use bind mounts, `bash server/run.sh all` still accepts `DRIVE_FOLDER`, `DATA_DIR` and `RESULTS_DIR` in the host environment. It uses the original host directories, independently of Compose volumes. Previous data in host directories is not automatically migrated into Docker volumes.
