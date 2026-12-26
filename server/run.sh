#!/usr/bin/env bash
# Execute on the Linux host where Docker and the NVIDIA runtime are installed.
set -euo pipefail
cd "$(dirname "$0")/.."
action=${1:-all}
data=${DATA_DIR:-"$HOME/coa-data"}
out=${RESULTS_DIR:-"$HOME/coa-results"}
name=${RUN_NAME:-a100}
runtime=${RUNTIME:-gpu}
image="coa-train:$runtime"
[[ "$runtime" == gpu || "$runtime" == cpu ]] || { echo 'RUNTIME must be cpu or gpu.' >&2; exit 2; }
[[ "$name" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid RUN_NAME.' >&2; exit 2; }
[[ "$data" == /* && "$out" == /* ]] || { echo 'Use absolute host paths for DATA_DIR and RESULTS_DIR.' >&2; exit 2; }
mkdir -p "$data" "$out"
common=(--rm --init --user "$(id -u):$(id -g)" --shm-size "${SHM_SIZE:-8g}")
compute=(--network none --mount "type=bind,src=$data,dst=/data" --mount "type=bind,src=$out,dst=/results")
extra=()
if [[ "$runtime" == gpu ]]; then
  compute+=(--gpus "device=${GPU_ID:-0}")
else
  extra+=(--cpu)
fi
build_image() { docker build --build-arg "RUNTIME=$runtime" -t "$image" .; }
check_gpu() { docker run "${common[@]}" "${compute[@]}" "$image" check "${extra[@]}"; }
prepare_data() {
  docker run "${common[@]}" --mount "type=bind,src=$data,dst=/data" -e DRIVE_FOLDER "$image" prepare
}
run_training() {
  local mode="$1"
  local models
  read -ra models <<< "${MODELS:-yolo26m yolo26l}"
  docker run "${common[@]}" "${compute[@]}" --name "coa-$name-$mode" "$image" "$mode" \
    --name "$name" --models "${models[@]}" --imgsz "${IMGSZ:-1536}" --batch "${BATCH:-4}" \
    --epochs "${EPOCHS:-100}" --workers "${WORKERS:-4}" "${extra[@]}" 2>&1 | tee -a "$out/$name-$mode.log"
}
case "$action" in
  build) build_image ;;
  check) check_gpu ;;
  prepare) prepare_data ;;
  train|smoke) run_training "$action" ;;
  all)
    [[ "$runtime" == gpu ]] || { echo 'Use smoke for CPU testing.' >&2; exit 2; }
    build_image
    check_gpu
    prepare_data
    run_training smoke
    run_training train
    ;;
  *) echo "Usage: bash server/run.sh {all|build|check|prepare|smoke|train}" >&2; exit 2 ;;
esac
