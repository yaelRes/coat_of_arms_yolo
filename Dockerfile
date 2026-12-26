# Build the GPU target by default. The CPU option runs the same pipeline on small fixtures.
ARG RUNTIME=gpu
FROM python:3.12-slim-bookworm AS assets
WORKDIR /opt/models
COPY server/fetch_models.py /tmp/fetch_models.py
RUN python /tmp/fetch_models.py

FROM python:3.12-slim-bookworm AS cpu
RUN pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu

FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime AS gpu
RUN python -c "import torch, torchvision; assert torch.version.cuda and torch.__version__.startswith('2.11.')"

FROM ${RUNTIME} AS training
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/yolo MPLCONFIGDIR=/tmp/mpl \
    HOME=/tmp MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir ultralytics==8.4.218 gdown==7.0.1 \
    && python -c "import cv2, torch, torchvision, ultralytics; assert torch.__version__.startswith('2.11.')"
WORKDIR /opt/coa
COPY --from=assets /opt/models/ /opt/models/
COPY coat.py v2.py tune_v2.py prepare.py evaluate_rotations.py ./
COPY server/*.py server/
COPY server/job.sh server/job.sh
ENV USER=trainer LOGNAME=trainer DATA_DIR=/data RESULTS_DIR=/results
# Docker copies these permissions into fresh named volumes at first use.
RUN install -d -o 10001 -g 10001 /data /results
ENTRYPOINT ["python", "-m", "server.train"]
CMD ["--help"]
