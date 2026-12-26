#!/usr/bin/env bash
# Runs inside the trainer container. The downloader has its own environment.
set -euo pipefail
[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid RUN_NAME' >&2; exit 2; }
read -ra candidates <<< "$MODELS"
python -m server.train check
python -m server.train smoke --name "$RUN_NAME" 2>&1 | tee -a "$RESULTS_DIR/$RUN_NAME-smoke.log"
python -m server.train train --name "$RUN_NAME" --models "${candidates[@]}" \
  --imgsz "$IMGSZ" --batch "$BATCH" --epochs "$EPOCHS" --workers "$WORKERS" \
  2>&1 | tee -a "$RESULTS_DIR/$RUN_NAME-train.log"
