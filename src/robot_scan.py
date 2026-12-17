"""
robot_scan.py - Use a JetCobot scan folder instead of a COLMAP reconstruction.

PIPELINE ROLE
-------------
A scan folder from the capture package holds the frames and, for every frame,
the camera pose in metres in the robot frame. Two things are made from it:

  write_known_pose_scene(...)  -> a training scene with the robot's cameras, no COLMAP run
      images/           undistorted frames, cropped to valid pixels
      sparse/0/         one PINHOLE camera, the robot poses, initial points
                        (the Go MVS cloud plus random background points)

  write_alignment_reference(...) -> reference.txt for scripts/colmap.sh
      one "image_name X Y Z" line per frame. COLMAP's model_aligner then moves,
      turns and scales its own reconstruction onto these camera centres, so a
      COLMAP scene also ends up in metres in the robot frame.

Both scenes then train with main.py in the same frame and units, so their
Gaussians can be compared with each other and with the Go MVS cloud.

SCAN FOLDER (files read here)
-----------------------------
    intrinsics_calibrated.json   fx, fy, cx, cy, width, height, distortion (OpenCV k1 k2 p1 p2 k3)
    poses_refined.json           {"frames": [{"image": "frames/000000.png", "T_world_cam": 16 numbers}, ...]}
    reconstruction/cloud.ply     the Go MVS cloud
T_world_cam maps camera to world (row-major 4x4), with OpenCV camera axes,
the same axes COLMAP uses.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from src.colmap_io import ColmapCamera, ColmapImage, rotmat_to_qvec, write_colmap_text
from src.ply import read_points

# Random background points (metres, robot frame): a box around the plant and the board it stands on.
# Without them, the background has no Gaussians to start from and gets filled with floaters.
BACKGROUND_BOX = ((-0.35, -0.35, -0.75), (0.35, 0.35, -0.43))
BACKGROUND_RGB = 160


@dataclass(frozen=True)
class ScanFrame:
    image: str               # path relative to the scan folder, e.g. frames/000000.png
    T_world_cam: np.ndarray  # (4, 4) camera -> world

    @property
    def name(self) -> str:
        return os.path.basename(self.image)


@dataclass(frozen=True)
class Intrinsics:
    K: np.ndarray            # (3, 3)
    distortion: np.ndarray   # OpenCV k1 k2 p1 p2 k3
    width: int
    height: int


def load_intrinsics(path: str) -> Intrinsics:
    with open(path) as f:
        d = json.load(f)
    K = np.array([[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1.0]])
    return Intrinsics(K, np.array(d["distortion"], float), int(d["width"]), int(d["height"]))


def load_frames(path: str) -> list[ScanFrame]:
    with open(path) as f:
        poses = json.load(f)
    frames = poses["frames"] if isinstance(poses, dict) else poses
    return [ScanFrame(fr["image"], np.array(fr["T_world_cam"], float).reshape(4, 4)) for fr in frames]


def write_alignment_reference(frames: list[ScanFrame], path: str) -> None:
    """reference.txt for COLMAP's model_aligner: the camera centre of every frame."""
    with open(path, "w") as f:
        for frame in frames:
            c = frame.T_world_cam[:3, 3]
            f.write(f"{frame.name} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")


def undistortion(intr: Intrinsics):
    """Pinhole camera for the undistorted images, cropped to valid pixels (no black corners).
    Returns the new K, the new size (w, h) and the two remap tables."""
    import cv2

    size = (intr.width, intr.height)
    K_new, (x0, y0, w, h) = cv2.getOptimalNewCameraMatrix(intr.K, intr.distortion, size, 0, size)
    K_new[0, 2] -= x0
    K_new[1, 2] -= y0
    # With the shifted K_new and size (w, h), the remap goes straight to the cropped image.
    map_x, map_y = cv2.initUndistortRectifyMap(intr.K, intr.distortion, None, K_new, (w, h), cv2.CV_32FC1)
    return K_new, (w, h), map_x, map_y


def background_points(count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.array(BACKGROUND_BOX[0]), np.array(BACKGROUND_BOX[1])
    xyz = lo + np.random.default_rng(seed).random((count, 3)) * (hi - lo)
    return xyz, np.full((count, 3), BACKGROUND_RGB, np.uint8)


def write_known_pose_scene(scan_dir: str, out_dir: str, poses_file: str = "poses_refined.json",
                           intrinsics_file: str = "intrinsics_calibrated.json", cloud: str | None = None,
                           random_points: int = 20_000) -> str:
    """Training scene with the robot's cameras and the Go MVS cloud as starting points.
    Returns a one-line summary."""
    import cv2

    intr = load_intrinsics(os.path.join(scan_dir, intrinsics_file))
    frames = load_frames(os.path.join(scan_dir, poses_file))
    K_new, (w, h), map_x, map_y = undistortion(intr)

    images_dir = os.path.join(out_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    images = []
    for image_id, frame in enumerate(frames, start=1):
        image = cv2.imread(os.path.join(scan_dir, frame.image))
        if image is None:
            raise FileNotFoundError(os.path.join(scan_dir, frame.image))
        cv2.imwrite(os.path.join(images_dir, frame.name), cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR))
        T_cam_world = np.linalg.inv(frame.T_world_cam)            # COLMAP stores world -> camera
        images.append(ColmapImage(image_id, rotmat_to_qvec(T_cam_world[:3, :3]), T_cam_world[:3, 3], 1, frame.name))

    camera = ColmapCamera(1, "PINHOLE", w, h, np.array([K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]]))
    cloud_xyz, cloud_rgb = read_points(cloud or os.path.join(scan_dir, "reconstruction", "cloud.ply"))
    bg_xyz, bg_rgb = background_points(random_points)
    write_colmap_text(os.path.join(out_dir, "sparse", "0"), camera, images,
                      np.vstack([cloud_xyz, bg_xyz]), np.vstack([cloud_rgb, bg_rgb]))

    return (f"{len(frames)} images {w}x{h} (pinhole fx {K_new[0, 0]:.1f}, cropped from {intr.width}x{intr.height}), "
            f"{len(cloud_xyz)} cloud + {random_points} random points -> {out_dir}")
