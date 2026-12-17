"""
apw_test.py - Check the robot-scan and comparison steps of the APW pipeline, on a CPU, in seconds.

    python tests/apw_test.py        (or: python -m pytest tests/apw_test.py)

Needs numpy, scipy and OpenCV, not PyTorch. Tests:
  1. PLY: binary and ASCII files read back what was written.
  2. Quaternions: rotmat_to_qvec inverts qvec_to_rotmat.
  3. Robot scene: a synthetic scan becomes a COLMAP scene with the same cameras, read back by colmap_io.
  4. Plant cloud: only opaque Gaussians inside the box are kept, with their base colour.
  5. Comparison: distances between two clouds in both directions.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from src.cloud_compare import compare, plant_cloud  # noqa: E402
from src.colmap_io import qvec_to_rotmat, read_colmap_model, rotmat_to_qvec  # noqa: E402
from src.ply import SH_C0, read_points, read_ply, write_ply, write_points  # noqa: E402
from src.robot_scan import load_frames, write_alignment_reference, write_known_pose_scene  # noqa: E402


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    return qvec_to_rotmat(q / np.linalg.norm(q))


def check_ply_roundtrip(tmp):
    rng = np.random.default_rng(0)
    xyz = rng.random((50, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, (50, 3)).astype(np.uint8)
    path = os.path.join(tmp, "points.ply")
    write_points(path, xyz, rgb)
    xyz2, rgb2 = read_points(path)
    assert np.allclose(xyz2, xyz) and np.array_equal(rgb2, rgb)

    ascii_path = os.path.join(tmp, "ascii.ply")
    with open(ascii_path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\n"
                "element face 0\nproperty list uchar int vertex_indices\nend_header\n1 2 3\n4 5 6\n")
    xyz3, rgb3 = read_points(ascii_path)
    assert np.allclose(xyz3, [[1, 2, 3], [4, 5, 6]]) and (rgb3 == 128).all()
    print("PASS 1  PLY files read back (binary and ASCII)")


def check_quaternions(tmp):
    rng = np.random.default_rng(1)
    for _ in range(200):
        R = random_rotation(rng)
        q = rotmat_to_qvec(R)
        assert q[0] >= 0 and np.allclose(qvec_to_rotmat(q), R, atol=1e-9)
    print("PASS 2  rotmat_to_qvec inverts qvec_to_rotmat")


def make_scan(root, n=4, size=(64, 48)):
    """Tiny scan folder: frames, intrinsics with distortion, poses and an MVS cloud."""
    import cv2

    rng = np.random.default_rng(2)
    os.makedirs(os.path.join(root, "frames"))
    os.makedirs(os.path.join(root, "reconstruction"))
    w, h = size
    intr = dict(fx=60.0, fy=61.0, cx=w / 2, cy=h / 2, width=w, height=h, distortion=[-0.2, 0.05, 0, 0, 0])
    with open(os.path.join(root, "intrinsics_calibrated.json"), "w") as f:
        json.dump(intr, f)
    frames = []
    for i in range(n):
        cv2.imwrite(os.path.join(root, "frames", f"{i:06d}.png"), rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
        T = np.eye(4)
        T[:3, :3] = random_rotation(rng)
        T[:3, 3] = rng.normal(size=3)
        frames.append({"image": f"frames/{i:06d}.png", "T_world_cam": T.ravel().tolist()})
    with open(os.path.join(root, "poses_refined.json"), "w") as f:
        json.dump({"frames": frames}, f)
    write_points(os.path.join(root, "reconstruction", "cloud.ply"), rng.random((30, 3)), np.full((30, 3), 7, np.uint8))
    return frames


def check_robot_scene(tmp):
    scan, scene = os.path.join(tmp, "scan"), os.path.join(tmp, "scene")
    frames = make_scan(scan)
    write_known_pose_scene(scan, scene, random_points=100)
    cameras, images, xyz, rgb = read_colmap_model(os.path.join(scene, "sparse", "0"))

    assert len(cameras) == 1 and cameras[1].model == "PINHOLE"
    assert len(images) == len(frames) and len(xyz) == 130 and (rgb[:30] == 7).all()
    for im, frame in zip(sorted(images.values(), key=lambda im: im.name), frames):
        T = np.array(frame["T_world_cam"]).reshape(4, 4)
        assert np.allclose(np.linalg.inv(im.world_to_camera()), T, atol=1e-6)
        assert os.path.exists(os.path.join(scene, "images", im.name))

    write_alignment_reference(load_frames(os.path.join(scan, "poses_refined.json")), os.path.join(tmp, "reference.txt"))
    first = open(os.path.join(tmp, "reference.txt")).readline().split()
    assert first[0] == "000000.png" and np.allclose([float(v) for v in first[1:]], np.reshape(frames[0]["T_world_cam"], (4, 4))[:3, 3], atol=1e-6)
    print("PASS 3  robot scan -> COLMAP scene with the same cameras, and the alignment reference")


def check_plant_cloud(tmp):
    xyz = np.array([[0, 0, -0.6], [0, 0, -0.6], [0.3, 0, -0.6], [0, 0, -0.8]])
    opacity_logit = np.array([3.0, -3.0, 3.0, 3.0])          # second one is nearly transparent
    f_dc = np.tile((np.array([1.0, 0.5, 0.0]) - 0.5) / SH_C0, (4, 1))
    path = os.path.join(tmp, "splat.ply")
    write_ply(path, ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"], np.c_[xyz, f_dc, opacity_logit])
    assert read_ply(path).shape == (4,)

    plant = plant_cloud(path)
    assert plant.total == 4 and plant.inside == 2 and len(plant.xyz) == 1
    assert np.array_equal(plant.rgb[0], [255, 128, 0])
    print("PASS 4  plant cloud keeps opaque Gaussians inside the box, with their colour")


def check_compare(tmp):
    a = np.array([[0.0, 0, 0], [0.01, 0, 0]])
    b = np.array([[0.0, 0, 0.002]])
    a_to_b, b_to_a = compare(a, b)
    assert np.isclose(b_to_a.median_mm, 2.0) and b_to_a.within_5mm_pct == 100
    assert np.isclose(a_to_b.median_mm, (2.0 + np.hypot(10, 2)) / 2) and a_to_b.within_5mm_pct == 50
    print("PASS 5  distances in both directions")


CHECKS = (check_ply_roundtrip, check_quaternions, check_robot_scene, check_plant_cloud, check_compare)


def run_all(tmp: str) -> None:
    for check in CHECKS:
        os.makedirs(os.path.join(tmp, check.__name__))
        check(os.path.join(tmp, check.__name__))


def test_apw(tmp_path):
    """Entry point for pytest."""
    run_all(str(tmp_path))


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="apw_test_")
    try:
        run_all(tmp)
        print("\nAll APW tests passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
