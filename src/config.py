"""
config.py - Every tunable setting of the pipeline, in one place.

PIPELINE ROLE
-------------
This is the first thing train.py reads. Every other module receives a `Config`
object instead of hard-coded numbers, so you can change an experiment from the
command line without touching code, and so the exact settings of each run are
saved next to its results (train.py writes config.json into the output folder).

Any field below automatically becomes a command-line flag, e.g.
    python train.py --data_dir data/plant01 --max_steps 7000 --downscale 2
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, field


@dataclass
class Config:
    # ------------------------------------------------------------------ data
    # Folder with the COLMAP project. Expected layout (COLMAP's default):
    #   data_dir/images/          <- the (undistorted) photos
    #   data_dir/sparse/0/        <- cameras.bin/.txt, images.bin/.txt, points3D.bin/.txt
    data_dir: str = "data/scene"
    images_subdir: str = "images"        # change if your photos live elsewhere inside data_dir
    sparse_subdir: str = "sparse/0"      # change if COLMAP wrote the model elsewhere

    # Divide image width/height by this factor when loading. 2 or 4 makes training
    # much faster and lighter on memory (useful on small GPUs / a Jetson).
    downscale: int = 1

    # Every `test_every`-th image is held out for evaluation and never trained on.
    # This is how you measure if the model generalises to unseen viewpoints,
    # not just memorises the training photos. 0 disables the split.
    test_every: int = 8

    # Where the loaded images are kept. "cuda" is fastest; "cpu" saves GPU memory
    # (images are then moved to the GPU one at a time during training).
    data_device: str = "cuda"

    # ------------------------------------------------------------------ output
    out_dir: str = "outputs/run"

    # ------------------------------------------------------------------ training length / logging
    max_steps: int = 30_000              # one step = render one training photo + one gradient update
    log_every: int = 100                 # print loss / number of Gaussians this often
    eval_steps: tuple = (7_000, 30_000)  # evaluate on held-out views at these steps
    save_steps: tuple = (7_000, 30_000)  # write .ply + checkpoint at these steps
    seed: int = 42

    # ------------------------------------------------------------------ rendering
    # "gsplat" = fast CUDA rasterizer (what you use for real).
    # "reference" = slow, pure-PyTorch renderer written for readability and for
    # running the tests on a CPU. Only usable for tiny images and few Gaussians.
    renderer: str = "gsplat"
    sh_degree: int = 3                   # max spherical-harmonics degree (0 = flat color, 3 = full view-dependence)
    sh_degree_interval: int = 1_000      # raise the active SH degree by 1 every N steps (coarse-to-fine color)
    white_background: bool = False       # background color used where no Gaussian covers a pixel
    near_plane: float = 0.01             # Gaussians closer to the camera than this are ignored
    far_plane: float = 1e10

    # ------------------------------------------------------------------ initialisation
    init_opacity: float = 0.1            # starting opacity of every Gaussian (0..1)
    init_scale_mult: float = 1.0         # multiply the starting size of every Gaussian

    # ------------------------------------------------------------------ loss
    # Total loss = (1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM)
    ssim_lambda: float = 0.2

    # ------------------------------------------------------------------ learning rates (Adam)
    # Position LR is multiplied by the scene size ("scene extent") so the same
    # setting works no matter which units COLMAP's reconstruction ended up in.
    lr_means_init: float = 1.6e-4
    lr_means_final: float = 1.6e-6       # position LR decays exponentially to this by max_steps
    lr_scales: float = 5e-3
    lr_quats: float = 1e-3
    lr_opacities: float = 5e-2
    lr_sh0: float = 2.5e-3
    lr_shN: float = 2.5e-3 / 20          # higher-order color terms learn 20x slower (avoids noisy colors)

    # ------------------------------------------------------------------ densification (clone / split / prune)
    refine_start: int = 500              # don't change the Gaussian population before this step
    refine_stop: int = 15_000            # ... or after this step (then only optimise)
    refine_every: int = 100              # how often clone/split/prune runs
    reset_opacity_every: int = 3_000     # periodically make all Gaussians nearly transparent (see densify.py)
    grow_grad2d: float = 2e-4            # screen-space gradient above which a Gaussian is "struggling"
    grow_scale3d: float = 0.01           # (x scene extent) below = small -> clone, above = large -> split
    prune_opacity: float = 0.005         # Gaussians more transparent than this are deleted
    prune_scale3d: float = 0.1           # (x scene extent) Gaussians bigger than this are deleted after first reset
    max_gaussians: int = 3_000_000       # hard cap so you never run out of GPU memory (0 = no cap)

    # ------------------------------------------------------------------ helpers
    @classmethod
    def from_cli(cls, argv=None) -> "Config":
        """Build a Config from command-line flags. Every field above becomes `--field_name`."""
        parser = argparse.ArgumentParser(description="Train 3D Gaussian Splatting on a COLMAP scene")
        for f in dataclasses.fields(cls):
            default = f.default if f.default is not dataclasses.MISSING else f.default_factory()
            if isinstance(default, bool):
                # Booleans: `--white_background` / `--no-white_background`
                parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=default)
            elif isinstance(default, tuple):
                # Tuples: `--eval_steps 2000 7000 30000`
                parser.add_argument(f"--{f.name}", type=int, nargs="+", default=list(default))
            else:
                parser.add_argument(f"--{f.name}", type=type(default), default=default)
        args = parser.parse_args(argv)
        values = vars(args)
        for f in dataclasses.fields(cls):
            if isinstance(values[f.name], list):
                values[f.name] = tuple(values[f.name])
        return cls(**values)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)
