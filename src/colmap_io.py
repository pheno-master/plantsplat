"""
colmap_io.py - Read the output of COLMAP (Structure-from-Motion).

PIPELINE ROLE
-------------
3DGS does not figure out where the photos were taken. COLMAP does that first and
writes three files into `sparse/0/`:

    cameras.*   -> the lens of each camera: image size, focal length, principal point
    images.*    -> for every photo: which camera took it and its POSE (rotation + position)
    points3D.*  -> a sparse cloud of 3D points (with colors) that COLMAP triangulated

dataset.py turns cameras+images into training views, and gaussians.py turns
points3D into the starting Gaussians. COLMAP writes either binary (.bin) or text
(.txt) files; both are supported here, binary is tried first.

CONVENTIONS (important!)
------------------------
* COLMAP stores the WORLD-TO-CAMERA transform: x_cam = R @ x_world + t.
  This is exactly the "view matrix" the rasterizer wants, so no inversion needed.
* Camera axes follow OpenCV: +x right, +y down, +z forward (looking direction).
* Quaternions are stored as (w, x, y, z).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import numpy as np

# ----------------------------------------------------------------------------
# Camera models. COLMAP supports many lens models; each stores a different
# number of parameters. We only need fx, fy, cx, cy (a pinhole camera). Lens
# distortion parameters are ignored, which is why you must UNDISTORT the images
# first (see README: `colmap image_undistorter`). After undistortion COLMAP
# writes PINHOLE cameras, which is what this code expects.
# ----------------------------------------------------------------------------
CAMERA_MODELS = {
    # id: (name, number_of_params)
    0: ("SIMPLE_PINHOLE", 3),    # f, cx, cy
    1: ("PINHOLE", 4),           # fx, fy, cx, cy
    2: ("SIMPLE_RADIAL", 4),     # f, cx, cy, k
    3: ("RADIAL", 5),            # f, cx, cy, k1, k2
    4: ("OPENCV", 8),            # fx, fy, cx, cy, k1, k2, p1, p2
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
MODEL_NAME_TO_ID = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}
# Models that store a single focal length "f" instead of separate fx, fy:
SINGLE_FOCAL_MODELS = {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "FOV",
                       "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}


@dataclass
class ColmapCamera:
    """One physical camera / lens setup (several photos can share it)."""
    camera_id: int
    model: str          # e.g. "PINHOLE"
    width: int          # image width in pixels the calibration refers to
    height: int
    params: np.ndarray  # raw COLMAP parameter vector (meaning depends on `model`)

    def intrinsics(self):
        """Return (fx, fy, cx, cy): focal lengths and principal point in pixels."""
        p = self.params
        if self.model in SINGLE_FOCAL_MODELS:
            return float(p[0]), float(p[0]), float(p[1]), float(p[2])
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])

    @property
    def has_distortion(self) -> bool:
        """True if this model has distortion terms we will ignore."""
        return self.model not in ("SIMPLE_PINHOLE", "PINHOLE")


@dataclass
class ColmapImage:
    """One registered photo and where it was taken from."""
    image_id: int
    qvec: np.ndarray    # (4,) rotation world->camera as quaternion (w, x, y, z)
    tvec: np.ndarray    # (3,) translation world->camera
    camera_id: int      # which ColmapCamera took it
    name: str           # file name inside the images folder

    def rotation_matrix(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    def world_to_camera(self) -> np.ndarray:
        """4x4 matrix mapping world points to camera coordinates (the 'view matrix')."""
        M = np.eye(4)
        M[:3, :3] = self.rotation_matrix()
        M[:3, 3] = self.tvec
        return M

    def camera_center(self) -> np.ndarray:
        """Camera position in world coordinates: C = -R^T t."""
        return -self.rotation_matrix().T @ self.tvec


def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


# ============================================================================
# Binary readers. Layout is documented in COLMAP's source (src/colmap/scene/
# reconstruction_io.cc). All numbers are little-endian.
# ============================================================================
def _read(f, fmt: str):
    """Read and unpack one struct of the given format from an open binary file."""
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def read_cameras_bin(path: str) -> dict[int, ColmapCamera]:
    cameras = {}
    with open(path, "rb") as f:
        (num,) = _read(f, "Q")                         # number of cameras (uint64)
        for _ in range(num):
            cam_id, model_id, w, h = _read(f, "iiQQ")  # int32, int32, uint64, uint64
            name, n_params = CAMERA_MODELS[model_id]
            params = np.array(_read(f, "d" * n_params))  # doubles
            cameras[cam_id] = ColmapCamera(cam_id, name, int(w), int(h), params)
    return cameras


def read_images_bin(path: str) -> dict[int, ColmapImage]:
    images = {}
    with open(path, "rb") as f:
        (num,) = _read(f, "Q")
        for _ in range(num):
            image_id, *rest = _read(f, "idddddddi")     # id, qw qx qy qz, tx ty tz, camera_id
            qvec, tvec, cam_id = np.array(rest[0:4]), np.array(rest[4:7]), rest[7]
            # File name: null-terminated string
            name = b""
            while (c := f.read(1)) != b"\x00":
                name += c
            # 2D keypoints of this image: we don't need them, skip 24 bytes each (x, y, point3D_id)
            (n_pts2d,) = _read(f, "Q")
            f.seek(24 * n_pts2d, os.SEEK_CUR)
            images[image_id] = ColmapImage(image_id, qvec, tvec, cam_id, name.decode("utf-8"))
    return images


def read_points3d_bin(path: str):
    """Returns (xyz (N,3) float, rgb (N,3) uint8)."""
    xyz, rgb = [], []
    with open(path, "rb") as f:
        (num,) = _read(f, "Q")
        for _ in range(num):
            _pid, x, y, z, r, g, b, _err = _read(f, "QdddBBBd")
            (track_len,) = _read(f, "Q")
            f.seek(8 * track_len, os.SEEK_CUR)          # skip the track (image_id int32, point2D_idx int32)
            xyz.append((x, y, z))
            rgb.append((r, g, b))
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


# ============================================================================
# Text readers (same information, human-readable). Lines starting with # are comments.
# ============================================================================
def _data_lines(path: str):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def read_cameras_txt(path: str) -> dict[int, ColmapCamera]:
    cameras = {}
    for line in _data_lines(path):
        el = line.split()
        cam_id, model, w, h = int(el[0]), el[1], int(el[2]), int(el[3])
        cameras[cam_id] = ColmapCamera(cam_id, model, w, h, np.array([float(v) for v in el[4:]]))
    return cameras


def read_images_txt(path: str) -> dict[int, ColmapImage]:
    images = {}
    # images.txt has TWO lines per image: the pose line, then a line of 2D points.
    # An image with zero keypoints has an EMPTY second line, so we can't use
    # _data_lines (which drops empty lines); read raw lines instead.
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f if not l.startswith("#")]
    for i in range(0, len(lines), 2):
        el = lines[i].split()
        if not el:
            continue
        image_id = int(el[0])
        qvec = np.array([float(v) for v in el[1:5]])
        tvec = np.array([float(v) for v in el[5:8]])
        cam_id = int(el[8])
        name = " ".join(el[9:])  # file names may contain spaces
        images[image_id] = ColmapImage(image_id, qvec, tvec, cam_id, name)
    return images


def read_points3d_txt(path: str):
    xyz, rgb = [], []
    for line in _data_lines(path):
        el = line.split()
        xyz.append([float(v) for v in el[1:4]])
        rgb.append([int(v) for v in el[4:7]])
    return np.array(xyz, dtype=np.float64).reshape(-1, 3), np.array(rgb, dtype=np.uint8).reshape(-1, 3)


# ============================================================================
# Public entry point
# ============================================================================
def read_colmap_model(sparse_dir: str):
    """
    Read a COLMAP sparse model folder (binary preferred, text as fallback).

    Returns
    -------
    cameras : dict camera_id -> ColmapCamera
    images  : dict image_id  -> ColmapImage
    xyz     : (N,3) sparse point positions
    rgb     : (N,3) sparse point colors (uint8)
    """
    def p(name):
        return os.path.join(sparse_dir, name)

    if os.path.exists(p("cameras.bin")):
        cameras = read_cameras_bin(p("cameras.bin"))
        images = read_images_bin(p("images.bin"))
        xyz, rgb = read_points3d_bin(p("points3D.bin"))
    elif os.path.exists(p("cameras.txt")):
        cameras = read_cameras_txt(p("cameras.txt"))
        images = read_images_txt(p("images.txt"))
        xyz, rgb = read_points3d_txt(p("points3D.txt"))
    else:
        raise FileNotFoundError(
            f"No COLMAP model found in '{sparse_dir}'. Expected cameras.bin/.txt, "
            f"images.bin/.txt and points3D.bin/.txt."
        )
    if len(xyz) == 0:
        raise ValueError("points3D is empty: COLMAP could not triangulate any points for this scene.")
    return cameras, images, xyz, rgb


# ============================================================================
# Text writer. Used for scenes whose cameras are already known (robot_scan.py):
# no COLMAP run, so images.txt has no 2D points and points3D.txt has no tracks.
# ============================================================================
def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (w, x, y, z) with w >= 0 (inverse of qvec_to_rotmat)."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def write_colmap_text(sparse_dir: str, camera: ColmapCamera, images: list[ColmapImage],
                      xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write cameras.txt, images.txt and points3D.txt: one camera, known poses, initial points."""
    os.makedirs(sparse_dir, exist_ok=True)
    with open(os.path.join(sparse_dir, "cameras.txt"), "w") as f:
        f.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[fx fy cx cy]\n")
        params = " ".join(f"{p:.6f}" for p in camera.params)
        f.write(f"{camera.camera_id} {camera.model} {camera.width} {camera.height} {params}\n")

    with open(os.path.join(sparse_dir, "images.txt"), "w") as f:
        f.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME (world-to-camera, OpenCV camera axes)\n")
        f.write("# POINTS2D[] (empty: known poses, no feature tracks)\n")
        for im in images:
            q, t = im.qvec, im.tvec
            f.write(f"{im.image_id} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} "
                    f"{t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {im.camera_id} {im.name}\n\n")

    with open(os.path.join(sparse_dir, "points3D.txt"), "w") as f:
        f.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] (empty tracks)\n")
        for i, (p, c) in enumerate(zip(xyz, rgb), start=1):
            f.write(f"{i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]} 0\n")
