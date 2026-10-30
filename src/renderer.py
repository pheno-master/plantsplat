"""
renderer.py - Turn the Gaussians + one camera into an image (differentiably).

PIPELINE ROLE
-------------
Called once per training step:  Gaussians + View  ->  rendered image.
Because every operation is differentiable, PyTorch can later trace the error in
the image back to every Gaussian's position, size, rotation, opacity and color.

Two interchangeable back-ends, chosen with `--renderer`:

  * render_gsplat     : the real one. Calls the gsplat CUDA rasterizer (tile-based,
                        sorts per tile, millions of Gaussians at interactive speed).
  * render_reference  : a slow, pure-PyTorch version of the SAME math, written to be
                        read. It compares every Gaussian against every pixel, so it
                        only works for tiny images (~100x100) and a few thousand
                        Gaussians. Used by the tests and for learning.

Both return the same dictionary:
    "image"   : (H, W, 3) rendered colors
    "alpha"   : (H, W, 1) how much of each pixel is covered by Gaussians (0..1)
    "depth"   : (H, W, 1) expected depth, only if return_depth=True (needed later for
                visibility checks when you attach multispectral values to 3D points)
    "means2d" : (1, N, 2) projected 2D centers. densify.py reads ITS GRADIENT to decide
                which Gaussians need cloning/splitting, so it must stay in the graph.
    "radii"   : (1, N) on-screen radius in pixels, 0 = not visible in this view.
"""

from __future__ import annotations

import torch

from src.gaussians import GaussianModel, covariance_3d


def render(model: GaussianModel, view, sh_degree: int, cfg, return_depth: bool = False) -> dict:
    """Dispatch to the back-end selected in the config."""
    bg = 1.0 if cfg.white_background else 0.0
    background = torch.full((3,), bg, device=model.means.device)
    if cfg.renderer == "gsplat":
        return render_gsplat(model, view, sh_degree, background, cfg, return_depth)
    if cfg.renderer == "reference":
        return render_reference(model, view, sh_degree, background, cfg, return_depth)
    raise ValueError(f"Unknown renderer '{cfg.renderer}' (use 'gsplat' or 'reference').")


# ============================================================================
# 1) gsplat back-end (use this for real data, needs an NVIDIA GPU)
# ============================================================================
def render_gsplat(model, view, sh_degree, background, cfg, return_depth=False) -> dict:
    from gsplat import rasterization  # imported here so the tests run without gsplat installed

    # "RGB+ED" = color plus Expected Depth as a 4th channel.
    render_mode = "RGB+ED" if return_depth else "RGB"

    colors_out, alphas, meta = rasterization(
        means=model.means,            # (N,3) world positions
        quats=model.quats,            # (N,4) unit quaternions
        scales=model.scales,          # (N,3) positive sizes (after exp)
        opacities=model.opacities,    # (N,)  in (0,1) (after sigmoid)
        colors=model.sh,              # (N,16,3) SH coefficients -> gsplat evaluates them per view
        viewmats=view.viewmat[None],  # (1,4,4) world->camera (batch of 1 camera)
        Ks=view.K[None],              # (1,3,3) intrinsics
        width=view.width,
        height=view.height,
        sh_degree=sh_degree,          # how many SH bands to USE right now (coarse-to-fine)
        near_plane=cfg.near_plane,
        far_plane=cfg.far_plane,
        backgrounds=background[None],  # (1,3) color for uncovered pixels
        render_mode=render_mode,
        packed=False,                 # keep one row per Gaussian in meta -> simpler bookkeeping in densify.py
    )

    radii = meta["radii"]
    if radii.dim() == 3:              # newer gsplat versions return separate x/y radii: (1,N,2)
        radii = radii.max(dim=-1).values

    out = {
        "image": colors_out[0, ..., :3],
        "alpha": alphas[0],
        "means2d": meta["means2d"],   # (1,N,2), part of the autograd graph
        "radii": radii,               # (1,N)
    }
    if return_depth:
        out["depth"] = colors_out[0, ..., 3:4]
    return out


# ============================================================================
# 2) Reference back-end: the same math in plain PyTorch, step by step
# ============================================================================
# Constants of the real spherical-harmonics basis functions (degrees 1..3).
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
SH_C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
         -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def eval_sh(sh: torch.Tensor, dirs: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Color of each Gaussian as seen from direction `dirs`.

    sh   : (N, K, 3) coefficients (K = (max_degree+1)^2)
    dirs : (N, 3) unit vectors from the camera to each Gaussian
    Spherical harmonics are to directions what a Fourier series is to time: a few
    smooth "patterns over the sphere" whose weighted sum gives a color that
    changes smoothly with viewing angle. Degree 0 is a single constant (flat color).
    """
    c = SH_C0 * sh[:, 0]
    if degree > 0:
        x, y, z = dirs[:, 0:1], dirs[:, 1:2], dirs[:, 2:3]
        c = c - SH_C1 * y * sh[:, 1] + SH_C1 * z * sh[:, 2] - SH_C1 * x * sh[:, 3]
        if degree > 1:
            xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
            c = (c + SH_C2[0] * xy * sh[:, 4] + SH_C2[1] * yz * sh[:, 5]
                 + SH_C2[2] * (2 * zz - xx - yy) * sh[:, 6]
                 + SH_C2[3] * xz * sh[:, 7] + SH_C2[4] * (xx - yy) * sh[:, 8])
            if degree > 2:
                c = (c + SH_C3[0] * y * (3 * xx - yy) * sh[:, 9]
                     + SH_C3[1] * xy * z * sh[:, 10]
                     + SH_C3[2] * y * (4 * zz - xx - yy) * sh[:, 11]
                     + SH_C3[3] * z * (2 * zz - 3 * xx - 3 * yy) * sh[:, 12]
                     + SH_C3[4] * x * (4 * zz - xx - yy) * sh[:, 13]
                     + SH_C3[5] * z * (xx - yy) * sh[:, 14]
                     + SH_C3[6] * x * (xx - 3 * yy) * sh[:, 15])
    return (c + 0.5).clamp_min(0.0)   # +0.5 so that all-zero coefficients mean mid-gray


def render_reference(model, view, sh_degree, background, cfg, return_depth=False) -> dict:
    H, W = view.height, view.width
    R, t = view.viewmat[:3, :3], view.viewmat[:3, 3]
    fx, fy, cx, cy = view.K[0, 0], view.K[1, 1], view.K[0, 2], view.K[1, 2]

    # ---- STEP 1: move every Gaussian center into the camera's coordinate frame
    p_cam = model.means @ R.T + t                          # (N,3)
    x, y, z = p_cam.unbind(-1)
    in_front = (z > cfg.near_plane) & (z < cfg.far_plane)  # Gaussians behind the camera are skipped
    z_safe = torch.where(in_front, z, torch.ones_like(z))  # avoids dividing by ~0 for skipped ones

    # ---- STEP 2: project the center to pixel coordinates (pinhole camera model)
    # u = fx * x/z + cx. We keep this tensor with an extra batch dimension and USE it
    # below, so its gradient (needed by densify.py) is actually computed.
    means2d = torch.stack([fx * x / z_safe + cx, fy * y / z_safe + cy], dim=-1)[None]  # (1,N,2)
    m2d = means2d[0]

    # ---- STEP 3: project the 3D shape (covariance) to a 2D ellipse
    # A perspective projection is not linear, so we linearise it at the center
    # (Jacobian J). Then cov2d = J * R * Sigma * R^T * J^T  (the "EWA splatting" formula).
    cov3d = covariance_3d(model.scales, model.params["quats"])            # (N,3,3) world frame
    cov_cam = R @ cov3d @ R.T                                             # (N,3,3) camera frame
    zeros = torch.zeros_like(z_safe)
    J = torch.stack([
        torch.stack([fx / z_safe, zeros, -fx * x / z_safe ** 2], -1),
        torch.stack([zeros, fy / z_safe, -fy * y / z_safe ** 2], -1),
    ], dim=-2)                                                            # (N,2,3)
    cov2d = J @ cov_cam @ J.transpose(1, 2)                               # (N,2,2)
    # +0.3 px^2 on the diagonal: every splat is at least ~1 pixel wide. This avoids
    # aliasing and invisible "infinitely thin" splats. gsplat does the same (eps2d).
    cov2d = cov2d + 0.3 * torch.eye(2, device=cov2d.device)

    # Inverse covariance ("conic") is what the bell-curve formula needs.
    a, b, c = cov2d[:, 0, 0], cov2d[:, 0, 1], cov2d[:, 1, 1]
    det = (a * c - b * b).clamp_min(1e-12)
    conic = torch.stack([c / det, -b / det, a / det], dim=-1)             # (N,3): inverse's [00, 01, 11]

    # On-screen radius: 3 standard deviations of the longest ellipse axis.
    mid = 0.5 * (a + c)
    lambda_max = mid + torch.sqrt((mid * mid - det).clamp_min(0.1))
    radii = torch.where(in_front, torch.ceil(3.0 * torch.sqrt(lambda_max)), torch.zeros_like(z)).long()[None]

    # ---- STEP 4: color of each Gaussian for this viewing direction
    cam_pos = -R.T @ t
    dirs = torch.nn.functional.normalize(model.means - cam_pos, dim=-1)
    rgb = eval_sh(model.sh, dirs, sh_degree)                              # (N,3)

    # ---- STEP 5: how strongly each Gaussian covers each pixel
    ys, xs = torch.meshgrid(torch.arange(H, device=z.device), torch.arange(W, device=z.device), indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5          # (P,2) pixel centers
    d = pix[None, :, :] - m2d[:, None, :]                                 # (N,P,2) offset pixel - center
    power = -0.5 * (conic[:, None, 0] * d[..., 0] ** 2
                    + 2 * conic[:, None, 1] * d[..., 0] * d[..., 1]
                    + conic[:, None, 2] * d[..., 1] ** 2)                 # (N,P) bell-curve exponent
    alpha = (model.opacities[:, None] * torch.exp(power)).clamp_max(0.99)
    alpha = alpha * in_front[:, None]                                     # skipped Gaussians contribute 0
    alpha = torch.where(alpha < 1.0 / 255.0, torch.zeros_like(alpha), alpha)  # ignore invisible contributions

    # ---- STEP 6: sort near -> far and alpha-blend (front-to-back compositing)
    order = torch.argsort(torch.where(in_front, z, torch.full_like(z, float("inf"))))
    alpha, rgb_s, z_s = alpha[order], rgb[order], z[order]
    # T_i = light still passing BEFORE Gaussian i = product of (1 - alpha_j) over all j in front of it
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:1]), 1.0 - alpha[:-1]], dim=0), dim=0)
    weight = alpha * T                                                    # (N,P) each Gaussian's share of each pixel

    color = weight.T @ rgb_s                                              # (P,3)
    acc = weight.sum(0)[:, None]                                          # (P,1) total coverage
    color = color + (1.0 - acc) * background                              # uncovered part shows the background

    out = {
        "image": color.reshape(H, W, 3),
        "alpha": acc.reshape(H, W, 1),
        "means2d": means2d,
        "radii": radii,
    }
    if return_depth:
        depth = (weight.T @ z_s[:, None]) / acc.clamp_min(1e-8)           # weighted mean depth per pixel
        out["depth"] = depth.reshape(H, W, 1)
    return out
