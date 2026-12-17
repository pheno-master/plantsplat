"""
cloud_compare.py - Cut the plant out of a trained splat and compare it with another point cloud.

PIPELINE ROLE
-------------
After training, splat.ply holds every Gaussian of the scene: plant, pot, board
and background. For the APW comparison only the plant matters:

  plant_cloud(...)   keeps the opaque Gaussians inside a box around the plant and
                     returns their centres with their base colour.
  compare(...)       nearest-neighbour distances between that cloud and the Go
                     MVS cloud, in both directions:
                       Gaussians -> MVS: how close the Gaussians lie to the MVS surface
                       MVS -> Gaussians: how much of the MVS surface the Gaussians cover

All lengths are metres in the robot frame, the frame of both robot scenes
(robot_scan.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from src.ply import read_splat

# Box around the APW plant (metres, robot frame): xmin ymin zmin xmax ymax zmax.
# The bottom is the board (z = -0.742), so the board itself is excluded.
PLANT_BOX = (-0.22, -0.22, -0.742, 0.22, 0.22, -0.43)


@dataclass(frozen=True)
class PlantCloud:
    xyz: np.ndarray     # (N, 3)
    rgb: np.ndarray     # (N, 3) uint8
    total: int          # Gaussians in the splat
    inside: int         # of those, inside the box


@dataclass(frozen=True)
class DistanceSummary:
    median_mm: float
    p90_mm: float
    within_5mm_pct: float

    def __str__(self) -> str:
        return f"median {self.median_mm:.2f} mm, 90% {self.p90_mm:.2f} mm, within 5 mm {self.within_5mm_pct:.0f}%"


def plant_cloud(splat_path: str, box=PLANT_BOX, min_opacity: float = 0.5) -> PlantCloud:
    xyz, opacity, rgb = read_splat(splat_path)
    box = np.asarray(box, float)
    inside = np.all((xyz >= box[:3]) & (xyz <= box[3:]), axis=1)
    keep = inside & (opacity >= min_opacity)
    return PlantCloud(xyz[keep], (255 * rgb[keep]).round().astype(np.uint8), len(xyz), int(inside.sum()))


def summarize(distances: np.ndarray) -> DistanceSummary:
    return DistanceSummary(float(1000 * np.median(distances)), float(1000 * np.percentile(distances, 90)),
                           float(100 * np.mean(distances < 0.005)))


def compare(a: np.ndarray, b: np.ndarray) -> tuple[DistanceSummary, DistanceSummary]:
    """(a -> b, b -> a): distance from every point of one cloud to the nearest point of the other."""
    return summarize(cKDTree(b).query(a)[0]), summarize(cKDTree(a).query(b)[0])
