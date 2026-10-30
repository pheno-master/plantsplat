# =============================================================================
# Makefile - Docker Compose targets.
#
# Typical use:
#     make docker-build                       # once, and after code changes
#     make gpu-check                          # once per machine
#     make colmap SCENE=plant01               # frames in data/plant01/raw -> COLMAP model
#     make train  SCENE=plant01               # -> outputs/plant01/
#     make train  SCENE=plant01 ARGS="--downscale 2 --max_steps 7000"
#     make pipeline SCENE=plant01             # colmap + train in one go
# =============================================================================

# Settings from .env (if present), e.g. DATA_DIR=/mnt/storage/plant_data
-include .env
DATA_DIR   ?= ./data
OUTPUT_DIR ?= ./outputs
SCENE      ?= test_plant_30_09_2026
ARGS       ?=

# Run containers as you, so output files belong to you on the host.
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)
export DATA_DIR OUTPUT_DIR

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm plant3d

.PHONY: docker-build gpu-check colmap train pipeline docker-smoketest docker-shell dirs

# Host folders must exist BEFORE Docker mounts them; otherwise Docker creates
# them owned by root and the container (running as you) can't write into them.
dirs:
	@mkdir -p "$(DATA_DIR)" "$(OUTPUT_DIR)" .cache/torch_extensions

docker-build:
	$(COMPOSE) build

# Is the GPU visible inside a container? If not, the host needs the NVIDIA Container Toolkit.
gpu-check: dirs
	$(RUN) nvidia-smi
	$(RUN) python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

colmap: dirs
	$(RUN) scripts/colmap.sh /data/$(SCENE)

train: dirs
	$(RUN) python main.py --data_dir /data/$(SCENE) --out_dir /outputs/$(SCENE) $(ARGS)

pipeline: colmap train

docker-smoketest: dirs
	$(RUN) python tests/smoke_test.py

# Interactive shell inside the container (for debugging / running colmap by hand).
docker-shell: dirs
	$(RUN) bash
