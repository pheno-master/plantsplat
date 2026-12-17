"""
dataset.py - Turn COLMAP output + photos into training views.

PIPELINE ROLE
-------------
The training loop repeatedly asks for "a photo and the camera it was taken
with". This module prepares exactly that: a list of `View` objects, each holding

    image    : the real photo as a float tensor (H, W, 3) in [0, 1]   -> the TARGET
    viewmat  : 4x4 world-to-camera matrix                            -> WHERE the camera was
    K        : 3x3 intrinsics matrix (focal lengths, principal point) -> HOW the lens projects

It also computes the "scene extent" (roughly, the radius of the camera rig),
which main.py and densify.py use to make thresholds independent of COLMAP's
arbitrary units.

NOTE ON UNITS
-------------
We do NOT rescale or re-center COLMAP's coordinates. The trained Gaussians live
in exactly the same coordinate frame as the COLMAP model. That matters for your
project: if you later give COLMAP metric scale (e.g. from robot forward
kinematics or a scale bar), the exported point cloud is directly metric too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from src.colmap_io import read_colmap_model
from src.split import split_test_names


@dataclass
class View:
    """One training/test example: a photo plus the camera that took it."""
    name: str              # image file name (handy for saving renders with matching names)
    image: torch.Tensor    # (H, W, 3) float32 in [0, 1]
    viewmat: torch.Tensor  # (4, 4) world -> camera
    K: torch.Tensor        # (3, 3) [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    width: int
    height: int

    def to(self, device) -> "View":
        """Copy of this view with all tensors on `device` (used when images are kept on CPU)."""
        return View(self.name, self.image.to(device, non_blocking=True), self.viewmat.to(device),
                    self.K.to(device), self.width, self.height)


class ColmapDataset:
    """
    Loads a COLMAP scene.

    Attributes after construction
    -----------------------------
    train_views, test_views : lists of View
    points_xyz  : (N,3) float tensor, sparse COLMAP points (used to initialise Gaussians)
    points_rgb  : (N,3) float tensor in [0,1], their colors
    scene_extent: float, radius of the camera positions around their center (x1.1)
    """

    def __init__(self, cfg):
        sparse_dir = os.path.join(cfg.data_dir, cfg.sparse_subdir)
        # `colmap image_undistorter` writes the model to data_dir/sparse/ (no "0"
        # subfolder), while `colmap mapper` writes sparse/0/. Accept both.
        if not any(os.path.exists(os.path.join(sparse_dir, f"cameras.{e}")) for e in ("bin", "txt")):
            alt = os.path.join(cfg.data_dir, "sparse")
            if any(os.path.exists(os.path.join(alt, f"cameras.{e}")) for e in ("bin", "txt")):
                sparse_dir = alt
        image_dir = os.path.join(cfg.data_dir, cfg.images_subdir)
        cameras, images, xyz, rgb = read_colmap_model(sparse_dir)

        # Warn once if the lens model has distortion we are going to ignore.
        distorted = {c.model for c in cameras.values() if c.has_distortion}
        if distorted:
            print(f"[dataset] WARNING: camera model(s) {distorted} include lens distortion, which this "
                  f"pipeline ignores. Run `colmap image_undistorter` first for best results (see README).")

        # Sort by file name so the train/test split is deterministic and reproducible.
        colmap_images = sorted(images.values(), key=lambda im: im.name)

        views = []
        for im in colmap_images:
            cam = cameras[im.camera_id]
            path = os.path.join(image_dir, im.name)
            if not os.path.exists(path):
                raise FileNotFoundError(f"COLMAP references '{im.name}' but '{path}' does not exist.")

            # ---- load the photo ------------------------------------------------
            pil = Image.open(path).convert("RGB")  # drops alpha channels; plants on RGB only
            if cfg.downscale > 1:
                new_size = (pil.width // cfg.downscale, pil.height // cfg.downscale)
                pil = pil.resize(new_size, Image.LANCZOS)  # LANCZOS = high-quality downsampling
            W, H = pil.width, pil.height
            image = torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)  # (H,W,3)

            # ---- intrinsics, rescaled to the size the image actually has now -----
            # COLMAP's numbers refer to cam.width x cam.height. If we downscaled
            # (or the files on disk are a different size), scale fx, fy, cx, cy accordingly.
            fx, fy, cx, cy = cam.intrinsics()
            sx, sy = W / cam.width, H / cam.height
            K = torch.tensor([[fx * sx, 0.0, cx * sx],
                              [0.0, fy * sy, cy * sy],
                              [0.0, 0.0, 1.0]], dtype=torch.float32)

            viewmat = torch.from_numpy(im.world_to_camera()).float()
            views.append(View(im.name, image.to(cfg.data_device), viewmat.to(cfg.data_device),
                              K.to(cfg.data_device), W, H))

        # ---- train / test split (by frame number, see split.py) ------------------
        test_names = split_test_names([v.name for v in views], cfg.test_every)
        self.test_views = [v for v in views if v.name in test_names]
        self.train_views = [v for v in views if v.name not in test_names]

        # ---- sparse points for initialisation ---------------------------------
        self.points_xyz = torch.from_numpy(xyz).float()
        self.points_rgb = torch.from_numpy(rgb).float() / 255.0

        # ---- scene extent ------------------------------------------------------
        # Same definition as the original 3DGS paper code: distance from the mean
        # camera position to the farthest camera, times 1.1. For a robot arm
        # orbiting a plant this is roughly the orbit radius.
        centers = np.stack([im.camera_center() for im in colmap_images])
        radius = np.linalg.norm(centers - centers.mean(0), axis=1).max()
        self.scene_extent = float(radius * 1.1) if radius > 0 else 1.0

        print(f"[dataset] test views: {', '.join(v.name for v in self.test_views) or 'none'}")
        print(f"[dataset] {len(self.train_views)} train / {len(self.test_views)} test views, "
              f"{len(self.points_xyz)} sparse points, image size {views[0].width}x{views[0].height}, "
              f"scene extent {self.scene_extent:.3f}")
