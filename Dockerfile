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
ARG VENV_PACKAGE=python3-venv

FROM ${RUNTIME} AS training
ARG RUNTIME
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
    YOLO_OFFLINE=true YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=/tmp/yolo MPLCONFIGDIR=/tmp/mpl \
    HOME=/tmp MPLBACKEND=Agg VIRTUAL_ENV=/opt/coa-venv
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 ca-certificates ${VENV_PACKAGE:-} \
    && rm -rf /var/lib/apt/lists/*
# The Ubuntu GPU base manages its system Python. Reuse its CUDA wheels in a private venv.
RUN python -m venv --system-site-packages "$VIRTUAL_ENV"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
RUN python -m pip install --no-cache-dir ultralytics==8.4.218 gdown==7.0.1 \
    && python -c "import cv2, gdown, os, sys, torch, torchvision, ultralytics; assert sys.prefix == os.environ['VIRTUAL_ENV']; assert torch.__version__.startswith('2.11.'); assert os.environ['RUNTIME'] != 'gpu' or torch.version.cuda"
WORKDIR /opt/coa
COPY --from=assets /opt/models/ /opt/models/
# ZIP extraction and restrictive host umasks can leave source files at 0600.
COPY --chmod=0644 coat.py v2.py tune_v2.py prepare.py evaluate_rotations.py ./
COPY --chmod=0644 server/*.py server/
COPY --chmod=0755 server/job.sh server/job.sh
ENV USER=trainer LOGNAME=trainer DATA_DIR=/data RESULTS_DIR=/results
# Docker copies these permissions into fresh named volumes at first use.
ARG TRAIN_UID=10001
ARG TRAIN_GID=10001
RUN install -d -o "${TRAIN_UID}" -g "${TRAIN_GID}" /data /results
USER ${TRAIN_UID}:${TRAIN_GID}
# Catch inaccessible files before Compose starts preparation on the server.
RUN python -m server.train --help >/dev/null && bash -n server/job.sh \
    && test -w /data && test -w /results
ENTRYPOINT ["python", "-m", "server.train"]
CMD ["--help"]
