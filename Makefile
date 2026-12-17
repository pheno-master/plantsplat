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
#
# APW comparison on one JetCobot scan (data/scans/<SCAN> with frames/, intrinsics_calibrated.json,
# poses_refined.json and reconstruction/cloud.ply from the capture and Go pipelines):
#     make apw SCAN=scan_2026-12-15T04-12-23_plant01
#   = images -> COLMAP -> 3DGS   (scene colmap_<SCAN>, aligned to the robot frame)
#   + Go pipeline -> 3DGS        (scene go_<SCAN>, refined poses + Go MVS cloud, no COLMAP)
#   + both compared with the Go MVS cloud (outputs/<scene>/compare_to_go_mvs.txt)
# =============================================================================

# bash with pipefail, so a failing command piped into tee still stops make.
SHELL       := bash
.SHELLFLAGS := -eo pipefail -c

# Settings from .env (if present), e.g. DATA_DIR=/mnt/storage/plant_data
-include .env
DATA_DIR   ?= ./data
OUTPUT_DIR ?= ./outputs
SCENE      ?= test_plant_30_09_2026
ARGS       ?=

# COLMAP options (see scripts/colmap.sh); the defaults keep the original behaviour.
MATCHER      ?= sequential
CAMERA_MODEL ?= SIMPLE_RADIAL

# APW comparison
SCAN      ?=
STEP      ?= 030000

# Run containers as you, so output files belong to you on the host.
export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)
export DATA_DIR OUTPUT_DIR

COMPOSE := docker compose
RUN     := $(COMPOSE) run --rm plantsplat

.PHONY: docker-build gpu-check colmap train pipeline docker-smoketest docker-shell dirs \
        prepare-colmap prepare-go compare apw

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
	$(COMPOSE) run --rm -e MATCHER=$(MATCHER) -e CAMERA_MODEL=$(CAMERA_MODEL) plantsplat scripts/colmap.sh /data/$(SCENE)

train: dirs
	$(RUN) python main.py --data_dir /data/$(SCENE) --out_dir /outputs/$(SCENE) $(ARGS)

pipeline: colmap train

docker-smoketest: dirs
	$(RUN) python tests/smoke_test.py
	$(RUN) python tests/apw_test.py

# Interactive shell inside the container (for debugging / running colmap by hand).
docker-shell: dirs
	$(RUN) bash

# ---- APW comparison -----------------------------------------------------------
# COLMAP scene: the raw frames, plus the robot camera centres so COLMAP's result is aligned to the robot frame.
prepare-colmap: dirs
	@test -n "$(SCAN)" || (echo "set SCAN=<scan folder in $(DATA_DIR)/scans>" && false)
	mkdir -p "$(DATA_DIR)/colmap_$(SCAN)/raw"
	cp "$(DATA_DIR)/scans/$(SCAN)/frames/"*.png "$(DATA_DIR)/colmap_$(SCAN)/raw/"
	$(RUN) python -m src.apw reference --scan /data/scans/$(SCAN) --out /data/colmap_$(SCAN)/reference.txt

# Go scene: the refined robot poses and the Go MVS cloud, straight from the scan folder (no COLMAP run).
prepare-go: dirs
	@test -n "$(SCAN)" || (echo "set SCAN=<scan folder in $(DATA_DIR)/scans>" && false)
	$(RUN) python -m src.apw prepare-go --scan /data/scans/$(SCAN) --out /data/go_$(SCAN)

# Opaque Gaussians inside the plant box, compared with the Go MVS cloud of the same scan.
compare: dirs
	@test -n "$(SCAN)" || (echo "set SCAN and SCENE" && false)
	$(RUN) python -m src.apw compare --splat /outputs/$(SCENE)/step_$(STEP)/splat.ply \
		--out /outputs/$(SCENE)/plant_gaussians.ply --mvs /data/scans/$(SCAN)/reconstruction/cloud.ply \
		| tee "$(OUTPUT_DIR)/$(SCENE)/compare_to_go_mvs.txt"

apw:
	@test -n "$(SCAN)" || (echo "set SCAN=<scan folder>" && false)
	$(MAKE) prepare-colmap SCAN=$(SCAN)
	$(MAKE) colmap SCENE=colmap_$(SCAN) MATCHER=exhaustive CAMERA_MODEL=OPENCV
	$(MAKE) train SCENE=colmap_$(SCAN)
	$(MAKE) compare SCENE=colmap_$(SCAN) SCAN=$(SCAN)
	$(MAKE) prepare-go SCAN=$(SCAN)
	$(MAKE) train SCENE=go_$(SCAN)
	$(MAKE) compare SCENE=go_$(SCAN) SCAN=$(SCAN)
