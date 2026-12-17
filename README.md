# plantsplat

A small, readable implementation of 3D Gaussian Splatting (3DGS) for RGB photos of plants. It trains a scene from photos with known cameras, and exports the result both as a splat for viewers and as a coloured point cloud for phenotyping.

The fast GPU rasterization comes from [gsplat](https://github.com/nerfstudio-project/gsplat). Everything else (the model, loss, optimizers, densification and export) is written out in `src/` with comments, so it can be read, changed and extended. The cameras come either from COLMAP (Structure-from-Motion on the photos) or directly from a robot scan with known poses.

The repo was written for a robot-arm plant scanner (a JetCobot with a camera, see the `capture` and Go MVS repositories). It compares 3DGS on COLMAP poses with 3DGS on the robot's own refined poses ([APW comparison](#apw-comparison)).

## Quick start

Everything runs in one Docker image (CUDA, PyTorch, gsplat, COLMAP). The host needs an NVIDIA driver, Docker with the Compose plugin and the NVIDIA Container Toolkit. [SETUP.md](SETUP.md) walks through installing them on Ubuntu, and covers reproducibility, HPC clusters and troubleshooting.

```bash
cp .env.example .env          # set DATA_DIR, OUTPUT_DIR and TORCH_CUDA_ARCH_LIST for this machine
make docker-build             # first time: 10-20 minutes
make gpu-check                # must print the GPU table and "CUDA available: True"
make docker-smoketest         # synthetic plant end to end, on the CPU, 1-2 minutes
```

Then put the photos of a scene in `$DATA_DIR/<scene>/raw/` and run COLMAP and training:

```bash
make pipeline SCENE=plant01                                      # = make colmap + make train
make train SCENE=plant01 ARGS="--downscale 2 --max_steps 7000"   # a quick preview run
```

The results land in `$OUTPUT_DIR/plant01/` ([outputs](#outputs)). Open `step_030000/splat.ply` in a 3DGS viewer such as [SuperSplat](https://superspl.at/editor), or `points.ply` in CloudCompare.

## How it works

```
photos ──► COLMAP (scripts/colmap.sh) ──┐
                                        ├──► <scene>/images + <scene>/sparse/0 ──► main.py ──► splat.ply, points.ply
robot scan ──► python -m src.apw ───────┘          (a COLMAP model)                (training)
```

A scene is always a COLMAP model: undistorted photos in `images/`, and `sparse/0/` with the camera (`cameras`), the pose of every photo (`images`) and starting points (`points3D`), as `.bin` or `.txt`. `main.py` trains on it in this order:

1. Load the photos and poses, and hold out every 8th frame as test views.
2. Create one Gaussian per starting point.
3. For each step, render a random training view, compare it with the photo (L1 + SSIM), and update every Gaussian parameter with Adam.
4. Every few hundred steps, clone, split and prune Gaussians, so the population grows where detail is missing.
5. At the evaluation steps, render the test views and write PSNR and SSIM.
6. Export the splat, the point cloud and a checkpoint.

| File | Role |
|---|---|
| `main.py` | the training loop, evaluation and export (the entry point) |
| `src/config.py` | every setting, each one also a command-line flag |
| `src/colmap_io.py` | read COLMAP models (`.bin` and `.txt`), write text models |
| `src/dataset.py` | photos + poses → views, train/test split, scene size |
| `src/split.py` | which frames are test views (by frame number) |
| `src/gaussians.py` | the scene: one row per Gaussian (position, size, rotation, opacity, colour) |
| `src/renderer.py` | Gaussians + camera → image (gsplat, or a slow pure-PyTorch reference) |
| `src/losses.py` | L1 + SSIM loss, PSNR |
| `src/optim.py` | one Adam optimizer per parameter, position learning-rate decay |
| `src/densify.py` | clone, split and prune during training, opacity reset |
| `src/export.py` | `splat.ply`, `points.ply`, `ckpt.pt` |
| `src/ply.py` | PLY reading and writing (numpy only), including the splat layout |
| `src/robot_scan.py` | a robot scan folder → a scene with known cameras, and the COLMAP alignment reference |
| `src/cloud_compare.py` | the plant Gaussians as a point cloud, distances to another cloud |
| `src/apw.py` | command line for the APW steps (`reference`, `prepare-go`, `compare`) |
| `scripts/colmap.sh` | photos → COLMAP model, optionally aligned to known camera centres |
| `tests/` | synthetic toy plant + smoke test (PyTorch), APW steps test (no PyTorch) |

The modules start with a comment block that explains their role in the pipeline, which is the best place to start reading.

## Inputs

**From photos with COLMAP.** `make colmap SCENE=<scene>` runs `scripts/colmap.sh` on `$DATA_DIR/<scene>/raw/`. It extracts and matches features, reconstructs the cameras, picks the largest model and undistorts the photos into `images/` and `sparse/`. The `raw/` folder is never changed. The script defaults suit video frames (`MATCHER=sequential`, `CAMERA_MODEL=SIMPLE_RADIAL`). Use `MATCHER=exhaustive` for unordered photos or rings of views around a plant, and `CAMERA_MODEL=OPENCV` for lenses with strong distortion. If `<scene>/reference.txt` exists (one `image_name X Y Z` line per photo), the model is moved, turned and scaled onto those camera centres, so the scene ends up in their frame and units. Check in the COLMAP GUI (`sparse_raw/`) that all photos were registered, since 3DGS training cannot repair a bad pose.

**From a robot scan with known poses.** `python -m src.apw prepare-go --scan <scan_dir> --out <scene>` skips COLMAP. It reads the scan folder from the `capture` package (`frames/`, `intrinsics_calibrated.json`, `poses_refined.json`, `reconstruction/cloud.ply`), undistorts the frames and crops them to valid pixels, and writes the robot poses and a pinhole camera as a COLMAP text model. The starting points are the Go MVS cloud plus 20 000 random grey points in a box around the plant and the board, so the background also has Gaussians to start from. Other poses or clouds can be chosen with `--poses`, `--cloud` and `--random-points`.

**Units.** Coordinates are never rescaled or re-centred, so the Gaussians live in the scene's own frame. Robot scenes and aligned COLMAP scenes are in metres in the robot frame, which makes `points.ply` metric as well.

## Training

```bash
make train SCENE=<scene> ARGS="--max_steps 7000 --downscale 2"
# or inside the container: python main.py --data_dir /data/<scene> --out_dir /outputs/<scene> [flags]
```

Every field in `src/config.py` is a flag. The ones most often changed:

| Flag | Default | When to change |
|---|---|---|
| `--downscale 2` | 1 | faster and less memory, a good first run |
| `--max_steps 7000` | 30000 | quick preview, 30 000 for final quality |
| `--sh_degree 0` | 3 | plain colours only: less memory, fewer view-dependent artefacts |
| `--max_gaussians 1000000` | 3 000 000 | small GPU or out-of-memory errors |
| `--white_background` | off | photos with a white backdrop |
| `--data_device cpu` | cuda | many photos and little GPU memory |
| `--test_every 8` | 8 | held-out frames (0 trains on everything) |
| `--seed 42` | 42 | repeated runs for mean and spread |

### Outputs

| Path in `$OUTPUT_DIR/<scene>/` | Contents |
|---|---|
| `step_XXXXXX/splat.ply` | the Gaussians in the standard 3DGS format, for viewers |
| `step_XXXXXX/points.ply` | Gaussian centres with opacity ≥ 0.5 as a coloured point cloud (CloudCompare, Open3D) |
| `step_XXXXXX/ckpt.pt` | the full model |
| `renders/step_XXXXXX/*.png` | render (left) next to the held-out photo (right) |
| `metrics.json` | PSNR and SSIM per test view and mean, number of Gaussians, training time |
| `config.json` | every setting of the run |

A held-out PSNR around 25–30 dB or higher usually means a good reconstruction. GPU rasterization is not bit-for-bit deterministic, so identical runs differ by a few hundredths of a dB. Report numbers over several seeds ([SETUP.md](SETUP.md#6-reproducing-results-exactly)).

## APW comparison

Two 3DGS scenes are trained per JetCobot scan, both in metres in the robot frame, and both tested on the same frames (0, 8, 16, 24, 32). The split goes by frame number, so a frame that COLMAP fails to register does not shift it.

| Scene | Poses | Camera | Starting points |
|---|---|---|---|
| `colmap_<scan>` | COLMAP from the images alone, then aligned to the robot camera centres | COLMAP's own (OPENCV), undistorted | COLMAP's sparse points |
| `go_<scan>` | refined robot poses (bundle adjustment in `capture`) | checkerboard calibration, undistorted | Go MVS cloud + 20 000 random points |

The scan folders go in `$DATA_DIR/scans/<scan>/`. One command runs everything for one scan (COLMAP, both trainings, both comparisons):

```bash
make apw SCAN=scan_2026-12-15T04-12-23_plant01
```

| Step | Make target | Command |
|---|---|---|
| frames + robot camera centres → `colmap_<scan>` | `prepare-colmap`, `colmap` | `python -m src.apw reference`, `scripts/colmap.sh` |
| scan → `go_<scan>` | `prepare-go` | `python -m src.apw prepare-go` |
| training | `train` | `python main.py` |
| plant Gaussians vs. Go MVS cloud | `compare` | `python -m src.apw compare` |

`compare` keeps the Gaussians with opacity ≥ 0.5 inside the plant box (x and y within ±0.22 m, z from -0.742 to -0.43 m, `--box` to change), writes them to `plant_gaussians.ply` and saves the nearest-neighbour distances to the Go MVS cloud in both directions in `compare_to_go_mvs.txt`. The Gaussians → MVS direction shows how close the Gaussians lie to the MVS surface. The MVS → Gaussians direction shows how much of the MVS surface they cover.

COLMAP's side is in `$DATA_DIR/colmap_<scan>/`. `alignment.log` shows how far COLMAP's cameras are from the robot's after the alignment, and `colmap model_analyzer --path <scene>/sparse` gives the registered images and mean reprojection error.

For a scene on the recorded (unrefined) robot poses, point `prepare-go` at those poses and their MVS cloud:

```bash
python -m src.apw prepare-go --scan /data/scans/<scan> --out /data/go_<scan>_recorded_poses \
    --poses poses.json --cloud /data/scans/<scan>/reconstruction_recorded_poses/cloud.ply
```

## Tests

```bash
make docker-smoketest         # both tests inside the image
python tests/apw_test.py      # APW steps only, needs numpy, scipy and OpenCV (no GPU, no PyTorch)
```

`tests/smoke_test.py` builds a toy plant, renders 24 synthetic photos of it, writes them as a COLMAP model, and trains on them with the slow reference renderer. It checks COLMAP reading, gradients, densification bookkeeping, training and export. `tests/apw_test.py` checks the PLY files, the robot-scene conversion, the plant cut-out and the distances.

## Notes for plant scans

- **Floaters.** The periodic opacity reset in `src/densify.py` is the built-in defence. For thin leaves, the next improvements are a background mask in the loss or a depth or normal regulariser, added in `src/losses.py` and the loop in `main.py`.
- **Background.** If the pot, table or room fills most of the photos, most Gaussians go there. Masking non-plant pixels and leaving them out of the loss keeps the capacity on the plant.
- **Depth.** `render(..., return_depth=True)` also returns a per-pixel depth map, which a visibility check needs when attaching other measurements (such as multispectral values) to 3D points.
- **Jetson.** Training on a Jetson Orin Nano is possible but slow and memory-limited. It is more practical to capture on the robot, train on a desktop GPU or a cluster, and copy the `.ply` files back.
