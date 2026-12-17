# Setting up a GPU machine for plantsplat

This guide takes a fresh Ubuntu machine with an NVIDIA GPU to the point where
`make pipeline SCENE=<name>` runs the whole plantsplat pipeline (COLMAP → 3D Gaussian
Splatting) inside Docker.

The host machine only needs four things. Everything else (CUDA toolkit, Python,
PyTorch, gsplat, COLMAP) lives inside the Docker image, so it is identical on
every machine.

| Layer | What it does | Installed on |
|---|---|---|
| NVIDIA driver | Lets the OS use the GPU | Host |
| Docker Engine | Runs containers | Host |
| Docker Compose plugin | Runs `docker-compose.yaml` | Host |
| NVIDIA Container Toolkit | Gives containers access to the GPU | Host |
| CUDA toolkit, Python, PyTorch, gsplat, COLMAP | The pipeline itself | Docker image |

Reference machine: Ubuntu, NVIDIA GeForce RTX 4090 (compute capability 8.9),
driver 580.178.04 (CUDA 13.0), base image `nvidia/cuda:12.6.3-devel-ubuntu24.04`.

---

## 0. Requirements and quick check

- Ubuntu 22.04 or 24.04 LTS (other recent Debian-based systems work with small changes).
- An NVIDIA GPU with compute capability 7.0 or newer (RTX 20xx and later).
- `sudo` rights. Steps 1–3 change the system; if you don't have sudo, ask the
  machine's administrator to do them (or see [No sudo / HPC clusters](#no-sudo--hpc-clusters)).
- About 40 GB of free disk space: the image is roughly 15 GB, plus datasets and outputs.

Check what is already installed:

```bash
lsb_release -ds                          # Ubuntu version
lspci | grep -i nvidia                   # is there an NVIDIA GPU?
nvidia-smi                               # driver installed and working?  (step 1)
docker --version                         # Docker Engine?                  (step 2)
docker compose version                   # Compose plugin?                 (step 2)
nvidia-ctk --version                     # Container Toolkit?              (step 3)
```

Skip every step whose check already works.

---

## 1. NVIDIA driver

Let Ubuntu pick the recommended driver:

```bash
sudo apt-get update
ubuntu-drivers devices                   # lists the GPU and the recommended driver
sudo ubuntu-drivers install              # installs the recommended one
sudo reboot
```

After the reboot:

```bash
nvidia-smi
```

The header shows `CUDA Version: X.Y`. This is the **newest CUDA version the
driver supports**, and it must be **equal to or newer than** the CUDA version of
the Docker base image (12.6 here). Any driver from the 560 series or later is fine.

> **Secure Boot:** if `nvidia-smi` fails after the reboot with "couldn't communicate
> with the NVIDIA driver", Secure Boot is probably blocking the driver. During
> installation Ubuntu asks you to set a password; on the next boot a blue "MOK
> management" screen appears, where you choose *Enroll MOK* and enter that password.
> Alternatively, disable Secure Boot in the BIOS.

---

## 2. Docker Engine and Docker Compose

Install Docker from **Docker's own repository**. Do not use the Ubuntu `docker.io`
package, the Snap package, or Docker Desktop: the Snap version and Docker
Desktop have problems with GPU access.

```bash
# Remove conflicting packages (it's fine if apt says they aren't installed)
for pkg in docker.io docker-doc docker-compose docker-compose-v2 podman-docker containerd runc; do
  sudo apt-get remove -y $pkg
done
sudo snap remove docker 2>/dev/null || true

# Add Docker's repository
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}") stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null

# Install Docker Engine, Buildx and the Compose plugin
sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

Allow your user to run Docker without `sudo` (log out and back in afterwards, or
run `newgrp docker` in the current terminal):

```bash
sudo usermod -aG docker $USER
```

> Membership of the `docker` group is equivalent to root access on the machine.
> On a shared machine, agree with the administrator before adding users.

Check:

```bash
docker run --rm hello-world
docker compose version                   # must be "Docker Compose version v2.x" or newer
```

Use `docker compose` (with a space). The old `docker-compose` (with a hyphen) is a
different, outdated program.

---

## 3. NVIDIA Container Toolkit

This is what lets containers use the GPU. Without it, Docker fails with
`could not select device driver "nvidia" with capabilities: [[gpu]]`.

```bash
# Add NVIDIA's repository
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Install it and register it with Docker
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

> Restarting Docker stops all running containers on the machine.

Check, using a small official CUDA image:

```bash
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi
```

You should see the same GPU table as on the host. If you do, the host is ready.

---

## 4. Project setup

```bash
git clone <your-repo-url> plantsplat
cd plantsplat
cp .env.example .env
```

Edit `.env`:

```bash
DATA_DIR=./data               # where datasets live on this machine (any host path)
OUTPUT_DIR=./outputs          # where results are written
TORCH_CUDA_ARCH_LIST=8.9      # this machine's GPU generation, see below
```

Find the right `TORCH_CUDA_ARCH_LIST` value:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

| GPU family | Value |
|---|---|
| RTX 20xx, T4 | 7.5 |
| A100 | 8.0 |
| RTX 30xx, A40, A6000 | 8.6 |
| RTX 40xx, L4, L40 | 8.9 |
| H100 | 9.0 |

Build the image and check that it sees the GPU:

```bash
make docker-build             # first time: 10-20 minutes
make gpu-check                # must print the GPU table and "CUDA available: True"
make docker-smoketest         # synthetic plant end to end; should end with "All smoke tests passed."
```

The first training run compiles gsplat's GPU kernels (a few minutes). They are
stored in `.cache/torch_extensions/` and reused afterwards. If you change GPU or
`TORCH_CUDA_ARCH_LIST`, delete that folder.

---

## 5. Running the pipeline

Put the frames of a scene in `$DATA_DIR/<scene>/raw/`, then:

```bash
make pipeline SCENE=plant01                         # COLMAP + training
# or step by step:
make colmap SCENE=plant01
make train  SCENE=plant01 ARGS="--downscale 2 --max_steps 7000"
```

| Path | Contents |
|---|---|
| `$DATA_DIR/plant01/raw/` | Your input frames (never modified) |
| `$DATA_DIR/plant01/images/`, `sparse/` | COLMAP output used for training (regenerated by `make colmap`) |
| `$DATA_DIR/plant01/sparse_raw/` | COLMAP's original model, for inspection in the COLMAP GUI |
| `$OUTPUT_DIR/plant01/step_XXXXXX/` | `splat.ply`, `points.ply`, `ckpt.pt` |
| `$OUTPUT_DIR/plant01/renders/` | Render vs. held-out photo, side by side |
| `$OUTPUT_DIR/plant01/config.json` | Every setting of the run |

Copying data in and results out from your own computer:

```bash
rsync -avP ./my_frames/ user@gpu-machine:~/plantsplat/data/plant01/raw/
rsync -avP user@gpu-machine:~/plantsplat/outputs/plant01/ ./results/plant01/
```

For long runs over SSH, start them inside `tmux` so they survive a disconnect:
`tmux new -s train`, run the command, detach with `Ctrl-b d`, reattach with
`tmux attach -t train`.

---

## 6. Reproducing results exactly

Docker fixes the software, but a few things still need to be pinned or recorded.

**Pin Python package versions.** Once a combination works, freeze it and use
the frozen file in the Dockerfile instead of `requirements.txt`:

```bash
docker compose run --rm plantsplat pip freeze > requirements.lock.txt
# Dockerfile:  COPY requirements.lock.txt /tmp/requirements.txt
git add requirements.lock.txt
```

**Pin the base image.** A tag like `12.6.3-devel-ubuntu24.04` can be updated by
NVIDIA. The digest cannot. The build log shows it
(`FROM docker.io/nvidia/cuda:12.6.3-devel-ubuntu24.04@sha256:...`); put the full
`tag@sha256:...` in the Dockerfile's `FROM` line.

**Record the environment with every result.** Save this next to the outputs of
each experiment you report:

```bash
{
  echo "date: $(date -Iseconds)"
  echo "git commit: $(git rev-parse HEAD) $(git diff --quiet || echo '(uncommitted changes!)')"
  echo "image: $(docker image inspect plantsplat:latest --format '{{.Id}}')"
  nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader
  docker compose run --rm plantsplat python -c \
    "import torch, gsplat; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| gsplat', gsplat.__version__)"
  docker compose run --rm plantsplat colmap help 2>&1 | head -1
} > outputs/plant01/environment.txt
```

**Archive the exact image** for the thesis (the image, not just the Dockerfile,
because rebuilding later may pull newer packages):

```bash
docker save plantsplat:latest | gzip > plantsplat_image_$(date +%Y%m%d).tar.gz   # ~6 GB
docker load < plantsplat_image_YYYYMMDD.tar.gz                                # on another machine
```

**Expect small run-to-run differences.** The seed (`--seed`, default 42) fixes the
view order and random splits, but GPU rasterization adds numbers in a
non-deterministic order, so two identical runs give slightly different results
(typically a few hundredths of a dB PSNR). For numbers you report, run each
configuration several times (e.g. 3 seeds) and report mean and spread.

Different GPU models can also give slightly different results. Report which GPU
the numbers come from.

---

## 7. APW comparison

The comparison of COLMAP + 3DGS with robot poses + 3DGS (`make apw SCAN=<scan>`) is described in
[README.md](README.md#apw-comparison).

## No sudo / HPC clusters

Clusters such as NTNU's IDUN usually do not allow Docker (it needs root), but
offer **Apptainer** (formerly Singularity), which can run the same image:

```bash
# On a machine with Docker: export the image
docker save plantsplat:latest -o plantsplat.tar
# On the cluster: convert and run (--nv gives GPU access)
apptainer build plantsplat.sif docker-archive://plantsplat.tar
apptainer exec --nv \
  -B $PWD/data:/data -B $PWD/outputs:/outputs -B $PWD/.cache/torch_extensions:/cache/torch_extensions \
  plantsplat.sif python /workspace/main.py --data_dir /data/plant01 --out_dir /outputs/plant01
```

Jobs are submitted through the cluster's scheduler (Slurm) rather than run
directly. Check the cluster's documentation for GPU job scripts.

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `could not select device driver "nvidia" with capabilities: [[gpu]]` | Container Toolkit missing or not registered | Step 3 (including `nvidia-ctk runtime configure` and the Docker restart) |
| `permission denied while trying to connect to the Docker daemon socket` | User not in the `docker` group | `sudo usermod -aG docker $USER`, then log out and in |
| `docker: 'compose' is not a docker command` | Compose plugin missing | `sudo apt-get install docker-compose-plugin` |
| `nvidia-smi` works on the host but not in the container | Docker restarted before the toolkit was configured, or Snap/Desktop Docker | Re-run the last two commands of step 3; check `docker info \| grep -i runtimes` lists `nvidia` |
| `CUDA driver version is insufficient for CUDA runtime version` | Host driver older than the image's CUDA | Update the driver (step 1), or use an older `nvidia/cuda` base image |
| `no kernel image is available for execution on the device` | `TORCH_CUDA_ARCH_LIST` doesn't match the GPU | Set the right value in `.env`, `rm -rf .cache/torch_extensions`, `make docker-build` |
| `Python.h: No such file or directory` / `Ninja is required` | Build tools missing | Only happens outside Docker; the image includes both |
| Output files owned by root, can't delete them | Folders were created by Docker before the first `make` | `sudo chown -R $USER: data outputs .cache`; always run through the `make` targets, which create the folders first |
| `make colmap`: `raw not found` | Frames not in `<scene>/raw/` | Move the frames there; `images/` is overwritten by COLMAP |
| CUDA out of memory during training | Too many Gaussians or too large images | `ARGS="--downscale 2"` or `ARGS="--max_gaussians 1000000"`
