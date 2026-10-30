"""
optim.py - The optimizers that nudge the Gaussian parameters.

PIPELINE ROLE
-------------
After loss.backward() every parameter tensor has a gradient ("which direction
makes the image worse"). The optimizers step each tensor a little in the
opposite direction.

We create ONE Adam optimizer PER parameter tensor (means, scales, ...) instead
of one optimizer for all of them. Two reasons:
  1. Each kind of parameter needs its own learning rate: positions must move in
     tiny steps, opacity can change quickly.
  2. densify.py adds/removes Gaussians, i.e. rows of these tensors. Adam keeps
     per-row memory (running averages of past gradients); with one optimizer
     per tensor it is simple to resize that memory alongside the tensor.
"""

from __future__ import annotations

import torch

from src.gaussians import GaussianModel


def create_optimizers(model: GaussianModel, cfg, scene_extent: float) -> dict[str, torch.optim.Adam]:
    lrs = {
        # Positions are in COLMAP units, which are arbitrary; scaling by the scene
        # extent makes "1.6e-4" mean "a small fraction of the scene" for any scene.
        "means": cfg.lr_means_init * scene_extent,
        "scales": cfg.lr_scales,
        "quats": cfg.lr_quats,
        "opacities": cfg.lr_opacities,
        "sh0": cfg.lr_sh0,
        "shN": cfg.lr_shN,
    }
    # eps=1e-15 (instead of Adam's default 1e-8): some gradients here are extremely
    # small; a large eps would silently shrink their updates to almost nothing.
    return {name: torch.optim.Adam([{"params": [model.params[name]], "lr": lr, "name": name}], eps=1e-15)
            for name, lr in lrs.items()}


def update_learning_rates(optimizers: dict, step: int, cfg, scene_extent: float) -> None:
    """
    Exponentially decay the POSITION learning rate from lr_means_init to
    lr_means_final over training: big moves early to find the surface, tiny
    moves late to settle exactly on it. Other learning rates stay constant.
    """
    t = min(step / max(cfg.max_steps, 1), 1.0)                       # 0 -> 1 over training
    lr = cfg.lr_means_init * (cfg.lr_means_final / cfg.lr_means_init) ** t
    for group in optimizers["means"].param_groups:
        group["lr"] = lr * scene_extent
