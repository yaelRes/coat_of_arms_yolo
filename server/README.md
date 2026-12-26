# Train on one NVIDIA A100 with Docker

Run these commands on the Linux GPU host, inside a GPU allocation if your institution uses a scheduler. The host needs Git, Docker Engine, an NVIDIA driver, and the NVIDIA Container Toolkit configured for Docker. The image supplies PyTorch and the CUDA runtime. Test with [NVIDIA's GPU container check](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html) if Docker cannot find the GPU.

## Start from extracted images

Run from the directory containing `compose.yaml` on the Ubuntu GPU server. Pass the path to the parent directory of the extracted collections. If you omit the path, the default is `../../coa` relative to this project. For example, a checkout at `/work/coa_yolo/coa-local` reads `/work/coa`.

```bash
bash server/local.sh /path/to/coa
docker compose logs -f
```

The launcher builds the image with your Linux user and group IDs so it can read privately extracted files. Use the account that owns the data. On first launch it saves the source path and IDs in a private, Git-ignored `.env` if one does not already exist. No shell exports, Drive credentials or ZIP files are needed. An existing `.env` is left alone. Always use the launcher with the desired path when changing configuration.

The source may contain collections directly or under a `symbols/` wrapper. The supported collections are `armorial_bellenville`, `armorial_de_berry`, `cleveland_medieval`, `commons_ecclesiastical_glass`, `commons_in_situ`, `commons_listed`, `commons_stained_glass`, `met_cloisters` and `wikimedia`. The last two Commons collections also accept their `_partly` names. Place original photographs beside each edited JSON file. Keep the `symbols/` review markers for listed and stained-glass folders. Crop images are excluded.

The first command waits for preparation. To follow progress during this step run `docker compose logs -f prepare` from another terminal in the same project. Training then runs in the background. Ctrl+C stops following logs. Check the service status with `docker compose ps -a`.

| Storage | Container path | Contents |
| --- | --- | --- |
| Server folder, read-only | `/source` | Original images and annotations, visible only during preparation |
| Docker volume `dataset` | `/data` | Prepared YOLO images, labels, manifest and snapshot |
| Docker volume `results` | `/results` | Training logs, checkpoints, evaluation and selected model |

After training completes, copy results to the server's current directory if desired. These commands also work with a stopped container.

```bash
docker compose cp trainer:/results/a100/best.pt ./best.pt
docker compose cp trainer:/results/a100/summary.json ./summary.json
```

Run the same launcher command to resume. The project `coa-yolo-local` has separate volumes from the previous Drive workflow. Preparation checks the edited labels and the original image sizes and modification times before reusing the dataset. If inputs change, start a new project with `COMPOSE_PROJECT_NAME=another-name bash server/local.sh /path/to/coa`. Use that same project name for all subsequent commands. Plain `docker compose down` keeps named volumes. **Avoid `docker compose down -v` because it deletes the dataset and trained weights.**

The default image uses PyTorch 2.11 with CUDA 12.8. The Docker build downloads dependencies and verifies the SHA-256 hashes of the three official [YOLO26](https://docs.ultralytics.com/models/yolo26/) starting models. Allow space for Docker image layers and build cache, plus at least 15 GB of free data and results space for the original collections.

## What happens

1. Build the image and check the pretrained model downloads.
2. Read the extracted collections from the server. Both preparation and training have networking disabled. Only the image build needs network access.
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
