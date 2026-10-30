"""
losses.py - How "wrong" a rendered image is compared with the real photo.

PIPELINE ROLE
-------------
The training loop renders a view, then calls `photometric_loss(render, photo)`.
The single number it returns is what loss.backward() differentiates; every
Gaussian gets nudged to make this number smaller.

Two complementary measures are combined (same as the original 3DGS paper):
  * L1   : average absolute per-pixel color difference. Gets colors right.
  * SSIM : structural similarity. Compares local patches (brightness, contrast,
           structure), so it cares about edges and texture - like leaf veins and
           leaf borders - which plain L1 tends to blur.
PSNR is only used for reporting quality on held-out views (higher is better).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _gaussian_window(size: int, sigma: float, channels: int, device) -> torch.Tensor:
    """A small 2D Gaussian blur kernel (size x size), one copy per color channel."""
    coords = torch.arange(size, dtype=torch.float32, device=device) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] @ g[None, :]                       # outer product -> (size,size)
    return window_2d.expand(channels, 1, size, size).contiguous()


def ssim(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """
    Structural similarity between two images of shape (H, W, C) in [0,1].
    Returns a scalar: 1 = identical, lower = less similar.

    For every 11x11 neighbourhood it compares local mean (brightness),
    local variance (contrast) and covariance (structure) of the two images.
    """
    x = img1.permute(2, 0, 1)[None]                           # (1,C,H,W) as conv2d expects
    y = img2.permute(2, 0, 1)[None]
    C = x.shape[1]
    w = _gaussian_window(window_size, 1.5, C, x.device)
    pad = window_size // 2

    # Local statistics via blurring (groups=C -> each channel blurred independently)
    mu_x = F.conv2d(x, w, padding=pad, groups=C)
    mu_y = F.conv2d(y, w, padding=pad, groups=C)
    sigma_x = F.conv2d(x * x, w, padding=pad, groups=C) - mu_x ** 2
    sigma_y = F.conv2d(y * y, w, padding=pad, groups=C) - mu_y ** 2
    sigma_xy = F.conv2d(x * y, w, padding=pad, groups=C) - mu_x * mu_y

    c1, c2 = 0.01 ** 2, 0.03 ** 2                             # small constants that prevent division by ~0
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / \
               ((mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2))
    return ssim_map.mean()


def photometric_loss(rendered: torch.Tensor, target: torch.Tensor, ssim_lambda: float):
    """
    The training objective: (1 - lambda) * L1 + lambda * (1 - SSIM).

    Returns (total_loss, l1, ssim_value) so the training loop can log the parts.
    """
    l1 = (rendered - target).abs().mean()
    s = ssim(rendered, target)
    loss = (1.0 - ssim_lambda) * l1 + ssim_lambda * (1.0 - s)
    return loss, l1, s


@torch.no_grad()
def psnr(rendered: torch.Tensor, target: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB. ~20 = blurry, ~30 = good, ~35+ = very good."""
    mse = ((rendered.clamp(0, 1) - target) ** 2).mean()
    return float(-10.0 * torch.log10(mse.clamp_min(1e-10)))
