"""
export.py - Save the trained scene to files other tools can open.

PIPELINE ROLE
-------------
The last step of training, and the hand-over to the rest of your thesis pipeline.

  save_splat_ply(...)   -> splat.ply
      The standard 3DGS file format (same field names as the original INRIA code).
      Opens in SuperSplat, the Polycam/Luma web viewers, nerfstudio, etc.
      Use it to LOOK at the result.

  save_point_cloud_ply(...) -> points.ply
      A plain colored point cloud: one point per Gaussian center that is opaque
      enough. Opens in CloudCompare, MeshLab, Open3D. This is the starting point
      for your phenotyping steps (segmentation, skeletonisation with PC-Skeletor,
      ICP against the TraitFinder scans).

  save_checkpoint / load_checkpoint -> ckpt.pt
      Everything needed to continue training or render later.

Both .ply files are written with numpy only (binary little-endian, see ply.py),
so no extra dependency is needed.
"""

from __future__ import annotations

import torch

from src.gaussians import GaussianModel, sh_to_rgb
from src.ply import write_ply, write_points


@torch.no_grad()
def save_splat_ply(model: GaussianModel, path: str) -> None:
    """Standard 3DGS .ply. Values are stored RAW (log-scales, logit-opacities),
    exactly as viewers expect."""
    p = {k: v.detach().cpu().float() for k, v in model.params.items()}
    N = p["means"].shape[0]
    f_dc = p["sh0"].reshape(N, 3)                             # (N,1,3) -> (N,3)
    # The original format stores the higher-order coefficients channel-major:
    # all R coefficients, then all G, then all B. Ours are (N, K, 3) -> transpose first.
    f_rest = p["shN"].transpose(1, 2).reshape(N, -1)          # (N, 3*K)
    normals = torch.zeros(N, 3)                               # unused, kept for format compatibility

    data = torch.cat([p["means"], normals, f_dc, f_rest, p["opacities"][:, None],
                      p["scales"], p["quats"]], dim=1).numpy()
    fields = (["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
              + [f"f_rest_{i}" for i in range(f_rest.shape[1])]
              + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"])
    write_ply(path, fields, data)
    print(f"[export] wrote {N} Gaussians to {path}")


@torch.no_grad()
def save_point_cloud_ply(model: GaussianModel, path: str, min_opacity: float = 0.5) -> None:
    """
    Plain XYZ + RGB point cloud of the Gaussian centers.

    min_opacity filters out faint Gaussians, which are mostly floaters and
    semi-transparent fill. Raise it for a cleaner (sparser) cloud, lower it for
    a denser (noisier) one.
    """
    keep = model.opacities >= min_opacity
    xyz = model.means[keep].cpu().numpy()
    rgb = (sh_to_rgb(model.params["sh0"][keep, 0]).clamp(0, 1) * 255).round().byte().cpu().numpy()
    write_points(path, xyz, rgb)
    print(f"[export] wrote {len(xyz)} points (opacity >= {min_opacity}) to {path}")


def save_checkpoint(model: GaussianModel, step: int, path: str) -> None:
    torch.save({"step": step, "model": model.state()}, path)


def load_checkpoint(path: str, device) -> tuple[GaussianModel, int]:
    ckpt = torch.load(path, map_location=device)
    return GaussianModel.from_state(ckpt["model"], device), ckpt["step"]
