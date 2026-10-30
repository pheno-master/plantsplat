"""
make_synthetic_scene.py - Build a tiny fake "plant" scene in COLMAP format.

PURPOSE
-------
Lets you check that the whole pipeline works (on a CPU, in about a minute)
before you have real photos or a GPU. It:

  1. builds a ground-truth set of Gaussians shaped like a toy plant
     (a stem plus a few flat, tilted leaves),
  2. renders it from cameras on an orbit, like the robot arm would,
  3. writes those renders as "photos" plus COLMAP cameras/images/points3D files,
     where points3D is a NOISY, PARTIAL subset of the true centers (to imitate
     COLMAP's imperfect sparse cloud).

Training should then recover images close to the ground truth.

    python tests/make_synthetic_scene.py --out data/synthetic --binary
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.gaussians import GaussianModel, rgb_to_sh  # noqa: E402
from src.renderer import render_reference  # noqa: E402


# ---------------------------------------------------------------------------- toy plant
def make_plant(seed=0) -> GaussianModel:
    g = torch.Generator().manual_seed(seed)
    means, scales, colors, quats = [], [], [], []

    # Stem: small brownish-green blobs along the z axis
    for z in np.linspace(-0.6, 0.4, 25):
        means.append([0.0, 0.0, z]); scales.append([0.03, 0.03, 0.03]); colors.append([0.35, 0.45, 0.15])
        quats.append([1, 0, 0, 0])

    # Leaves: flat (thin in one axis) green blobs arranged around the stem
    for k in range(5):
        ang = 2 * np.pi * k / 5
        height = -0.3 + 0.15 * k
        direction = np.array([np.cos(ang), np.sin(ang), 0.3])
        for s in np.linspace(0.1, 0.55, 12):
            jitter = torch.randn(3, generator=g).numpy() * 0.02
            means.append(list(direction * s + np.array([0, 0, height]) + jitter))
            scales.append([0.07, 0.05, 0.008])                           # flat like a leaf
            shade = 0.15 * float(torch.rand(1, generator=g))
            colors.append([0.15 + shade, 0.55 + shade, 0.15])
            # tilt the leaf blob around z towards its direction
            half = ang / 2
            quats.append([np.cos(half), 0, 0, np.sin(half)])

    params = dict(
        means=torch.tensor(means, dtype=torch.float32),
        scales=torch.log(torch.tensor(scales, dtype=torch.float32)),
        quats=torch.tensor(quats, dtype=torch.float32),
        opacities=torch.logit(torch.full((len(means),), 0.95)),
        sh0=rgb_to_sh(torch.tensor(colors, dtype=torch.float32))[:, None, :],
        shN=torch.zeros(len(means), 15, 3),
    )
    return GaussianModel(params, max_sh_degree=3)


# ---------------------------------------------------------------------------- cameras
def look_at(cam_pos: np.ndarray, target=np.zeros(3), up=np.array([0, 0, 1.0])) -> np.ndarray:
    """World-to-camera 4x4 in OpenCV convention (+x right, +y down, +z forward)."""
    f = target - cam_pos; f /= np.linalg.norm(f)
    r = np.cross(f, up); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])                     # rows = camera axes in world coords
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = -R @ cam_pos
    return M


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> quaternion (w,x,y,z), the inverse of colmap_io.qvec_to_rotmat."""
    K = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return q if q[0] >= 0 else -q


# ---------------------------------------------------------------------------- COLMAP writers
def write_text(sparse, W, H, f, poses, names, pts, cols):
    with open(os.path.join(sparse, "cameras.txt"), "w") as fh:
        fh.write(f"1 PINHOLE {W} {H} {f} {f} {W / 2} {H / 2}\n")
    with open(os.path.join(sparse, "images.txt"), "w") as fh:
        for i, (M, n) in enumerate(zip(poses, names), start=1):
            q, t = rotmat_to_qvec(M[:3, :3]), M[:3, 3]
            fh.write(f"{i} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 {n}\n\n")  # empty 2D-points line
    with open(os.path.join(sparse, "points3D.txt"), "w") as fh:
        for i, (p, c) in enumerate(zip(pts, cols), start=1):
            fh.write(f"{i} {p[0]} {p[1]} {p[2]} {c[0]} {c[1]} {c[2]} 0.5\n")


def write_binary(sparse, W, H, f, poses, names, pts, cols):
    with open(os.path.join(sparse, "cameras.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", 1))
        fh.write(struct.pack("<iiQQ", 1, 1, W, H))              # id, model 1 = PINHOLE
        fh.write(struct.pack("<dddd", f, f, W / 2, H / 2))
    with open(os.path.join(sparse, "images.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", len(poses)))
        for i, (M, n) in enumerate(zip(poses, names), start=1):
            q, t = rotmat_to_qvec(M[:3, :3]), M[:3, 3]
            fh.write(struct.pack("<idddddddi", i, *q, *t, 1))
            fh.write(n.encode() + b"\x00")
            fh.write(struct.pack("<Q", 1))                      # one dummy 2D point (exercises the skip logic)
            fh.write(struct.pack("<ddq", 1.0, 2.0, -1))
    with open(os.path.join(sparse, "points3D.bin"), "wb") as fh:
        fh.write(struct.pack("<Q", len(pts)))
        for i, (p, c) in enumerate(zip(pts, cols), start=1):
            fh.write(struct.pack("<QdddBBBd", i, *p, *[int(v) for v in c], 0.5))
            fh.write(struct.pack("<Q", 1))                      # track of length 1
            fh.write(struct.pack("<ii", 1, 0))


# ---------------------------------------------------------------------------- main
def main(out: str, size: int = 64, n_views: int = 24, binary: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    plant = make_plant(seed)
    img_dir, sparse = os.path.join(out, "images"), os.path.join(out, "sparse", "0")
    os.makedirs(img_dir, exist_ok=True); os.makedirs(sparse, exist_ok=True)

    W = H = size
    f = 0.9 * size                                               # focal length in pixels (~58 deg FOV)
    K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], dtype=torch.float32)
    cfg = SimpleNamespace(near_plane=0.01, far_plane=1e10)

    poses, names = [], []
    for i in range(n_views):
        # Two rings at different heights, like a robot arm orbiting a pot
        ang = 2 * np.pi * i / (n_views // 2)
        elev = 0.4 if i % 2 == 0 else 1.2
        cam = np.array([2.2 * np.cos(ang), 2.2 * np.sin(ang), elev])
        M = look_at(cam)
        view = SimpleNamespace(viewmat=torch.tensor(M, dtype=torch.float32), K=K, width=W, height=H)
        with torch.no_grad():
            img = render_reference(plant, view, 0, torch.ones(3) * 0.0, cfg)["image"].clamp(0, 1)
        name = f"img_{i:03d}.png"
        Image.fromarray((img.numpy() * 255).round().astype(np.uint8)).save(os.path.join(img_dir, name))
        poses.append(M); names.append(name)

    # Imperfect "COLMAP" sparse cloud: 40% of the true centers, jittered, with dull colors
    gt = plant.means.detach().numpy()
    idx = rng.choice(len(gt), size=int(0.4 * len(gt)), replace=False)
    pts = gt[idx] + rng.normal(0, 0.03, size=(len(idx), 3))
    cols = np.clip(rng.normal(110, 20, size=(len(idx), 3)), 0, 255).astype(int)

    (write_binary if binary else write_text)(sparse, W, H, f, poses, names, pts, cols)
    print(f"[synthetic] {n_views} views ({W}x{H}), {len(pts)} sparse points -> {out} "
          f"({'binary' if binary else 'text'} COLMAP model)")
    return plant


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--n_views", type=int, default=24)
    ap.add_argument("--binary", action="store_true")
    a = ap.parse_args()
    main(a.out, a.size, a.n_views, a.binary)
