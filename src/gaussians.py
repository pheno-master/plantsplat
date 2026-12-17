"""
gaussians.py - The scene itself: a big table of soft 3D blobs.

PIPELINE ROLE
-------------
This is the thing being learned. There is no neural network: the "model" is
just these tensors, one row per Gaussian. The renderer turns them into an
image, the loss compares that image to a photo, and the optimizer nudges the
numbers in these tensors.

    name        shape      stored as        what it means                         activation
    ---------   --------   --------------   -----------------------------------   ------------
    means       (N, 3)     raw              center position in world space        none
    scales      (N, 3)     log(size)        size along the blob's 3 axes          exp()
    quats       (N, 4)     raw quaternion   rotation of the blob (w, x, y, z)     normalize
    opacities   (N,)       logit(opacity)   how opaque the blob is                sigmoid()
    sh0         (N, 1, 3)  SH coefficient   base color (view-independent)         (renderer)
    shN         (N, K, 3)  SH coefficients  extra color that changes with angle   (renderer)

WHY "STORED AS" ISN'T THE REAL VALUE
------------------------------------
The optimizer can push a number to any value, including negative ones. A
negative size or an opacity of 1.7 would be meaningless. So we store log(size)
and logit(opacity), and convert with exp() and sigmoid() when rendering.
exp() of anything is positive; sigmoid() of anything lies in (0, 1).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from scipy.spatial import cKDTree

from src.ply import SH_C0

# The renderer computes color = SH_C0 * sh0 + 0.5 (+ higher-order terms), so to make a
# Gaussian start with a given RGB color we invert that formula. SH_C0 (the constant of the
# degree-0 SH basis function) lives in ply.py, which reads splat files without PyTorch.


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    """RGB in [0,1] -> degree-0 SH coefficient that renders as that RGB."""
    return (rgb - 0.5) / SH_C0


def sh_to_rgb(sh0: torch.Tensor) -> torch.Tensor:
    """Inverse of rgb_to_sh (used when exporting a plain colored point cloud)."""
    return sh0 * SH_C0 + 0.5


def num_sh_bases(degree: int) -> int:
    """How many SH coefficients a given degree needs per color channel: (degree+1)^2.
    Degree 0 -> 1 (flat color), 1 -> 4, 2 -> 9, 3 -> 16."""
    return (degree + 1) ** 2


def nearest_neighbor_distance(xyz: torch.Tensor, k: int = 3) -> torch.Tensor:
    """
    For every point, the average distance to its k nearest OTHER points.

    Used to pick a sensible starting size per Gaussian: in dense regions the
    blobs start small, in sparse regions they start big enough to touch their
    neighbours, so the initial scene has no holes.
    """
    pts = xyz.detach().cpu().numpy()
    tree = cKDTree(pts)
    # query k+1 because the closest point to each point is itself (distance 0)
    dist, _ = tree.query(pts, k=min(k + 1, len(pts)))
    dist = dist[:, 1:] if dist.ndim == 2 else dist[:, None]
    d = torch.from_numpy(dist).float().mean(dim=1)
    return d.clamp_min(1e-7)  # avoid log(0) for duplicate points


class GaussianModel(nn.Module):
    """Holds all Gaussian parameters in an nn.ParameterDict called `params`.

    A ParameterDict (instead of separate attributes) makes it easy for densify.py
    to loop over every tensor and add/remove rows consistently."""

    def __init__(self, params: dict[str, torch.Tensor], max_sh_degree: int):
        super().__init__()
        self.params = nn.ParameterDict({k: nn.Parameter(v) for k, v in params.items()})
        self.max_sh_degree = max_sh_degree  # the highest SH degree this model has storage for

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_points(cls, xyz: torch.Tensor, rgb: torch.Tensor, cfg, device) -> "GaussianModel":
        """
        Create one Gaussian per COLMAP sparse point.

        xyz : (N,3) positions -> become `means`
        rgb : (N,3) colors in [0,1] -> become the base color `sh0`
        """
        N = xyz.shape[0]

        # Size: isotropic (a sphere) with radius = mean distance to 3 nearest neighbours.
        dist = nearest_neighbor_distance(xyz) * cfg.init_scale_mult
        log_scales = torch.log(dist)[:, None].repeat(1, 3)            # (N,3)

        # Rotation: identity quaternion (w=1, x=y=z=0) for everyone. A sphere has no
        # meaningful rotation yet; the optimizer will tilt blobs as they stretch.
        quats = torch.zeros(N, 4)
        quats[:, 0] = 1.0

        # Opacity: everyone starts fairly transparent (init_opacity=0.1). Starting
        # opaque would let the first blobs hide everything behind them.
        opacities = torch.logit(torch.full((N,), cfg.init_opacity))

        # Color: base color from COLMAP; all view-dependent terms start at zero.
        sh0 = rgb_to_sh(rgb)[:, None, :]                              # (N,1,3)
        shN = torch.zeros(N, num_sh_bases(cfg.sh_degree) - 1, 3)      # (N,15,3) for degree 3

        params = dict(means=xyz.clone(), scales=log_scales, quats=quats,
                      opacities=opacities, sh0=sh0, shN=shN)
        return cls({k: v.float().to(device) for k, v in params.items()}, cfg.sh_degree)

    # ------------------------------------------------------------------ convenient accessors
    @property
    def num_gaussians(self) -> int:
        return self.params["means"].shape[0]

    @property
    def means(self) -> torch.Tensor:
        return self.params["means"]

    @property
    def scales(self) -> torch.Tensor:
        """Actual sizes (positive)."""
        return torch.exp(self.params["scales"])

    @property
    def quats(self) -> torch.Tensor:
        """Unit quaternions (a quaternion only describes a rotation if its length is 1)."""
        return nn.functional.normalize(self.params["quats"], dim=-1)

    @property
    def opacities(self) -> torch.Tensor:
        """Actual opacities in (0,1)."""
        return torch.sigmoid(self.params["opacities"])

    @property
    def sh(self) -> torch.Tensor:
        """All color coefficients stacked: (N, (deg+1)^2, 3)."""
        return torch.cat([self.params["sh0"], self.params["shN"]], dim=1)

    # ------------------------------------------------------------------ save / load
    def state(self) -> dict:
        return {"params": {k: v.detach().cpu() for k, v in self.params.items()},
                "max_sh_degree": self.max_sh_degree}

    @classmethod
    def from_state(cls, state: dict, device) -> "GaussianModel":
        return cls({k: v.to(device) for k, v in state["params"].items()}, state["max_sh_degree"])


# ============================================================================
# Geometry helpers. gsplat computes these internally on the GPU; they are here
# so you can see the math, and because densify.py (splitting) and the
# reference renderer need them.
# ============================================================================
def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(N,4) quaternions (w,x,y,z) -> (N,3,3) rotation matrices."""
    q = nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1)
    return R.reshape(-1, 3, 3)


def covariance_3d(scales: torch.Tensor, quats: torch.Tensor) -> torch.Tensor:
    """
    The 3x3 'shape matrix' of each Gaussian: Sigma = R S S^T R^T.

    Read it as: take a unit sphere, stretch it by `scales` along x/y/z (S), then
    rotate it (R). Building Sigma this way guarantees it is always a valid
    (positive semi-definite) covariance, which a freely optimized 3x3 matrix
    would not be.
    """
    R = quat_to_rotmat(quats)
    M = R * scales[:, None, :]          # same as R @ diag(scales), but cheaper
    return M @ M.transpose(1, 2)


def logit_float(x: float) -> float:
    """logit() for a Python float (used by the opacity reset)."""
    return math.log(x / (1 - x))
