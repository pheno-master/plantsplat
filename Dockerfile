# =============================================================================
# plantsplat - one image with everything the pipeline needs:
#   COLMAP (camera poses) + Python + PyTorch + gsplat (training).
#
# Code is baked into the image. Data and outputs are NOT: docker-compose.yml
# mounts them from the host, so you never rebuild the image for new photos.
# =============================================================================

# CUDA "devel" image: contains nvcc, which gsplat needs to compile its GPU kernels.
# Use a CUDA version no newer than what the host driver supports (see `nvidia-smi`).
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

# python3-dev  -> Python.h (needed to compile gsplat's Python bindings)
# ninja-build  -> build tool PyTorch uses for that compile
# colmap       -> Ubuntu's build is CPU-only; scripts/colmap.sh runs it accordingly
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-venv \
        build-essential ninja-build git \
        colmap \
    && rm -rf /var/lib/apt/lists/*

# Ubuntu 24.04 forbids system-wide pip installs, so use a venv inside the image.
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# Python dependencies. Copied before the code so code edits don't reinstall them.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# COPY requirements.lock.txt /tmp/requirements.lock.txt
# RUN pip install --no-cache-dir -r /tmp/requirements.lock.txt

# Runtime settings:
#  - compiled gsplat kernels go to a mounted folder, so they survive container restarts
#  - HOME=/tmp because the container runs as your host user, who has no home dir in here
#  - COLMAP links Qt; "offscreen" stops it from looking for a display
ENV TORCH_EXTENSIONS_DIR=/cache/torch_extensions \
    HOME=/tmp \
    QT_QPA_PLATFORM=offscreen \
    PYTHONUNBUFFERED=1

WORKDIR /workspace
COPY . /workspace
RUN chmod +x /workspace/scripts/*.sh
