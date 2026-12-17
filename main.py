"""
main.py - Run the whole pipeline: COLMAP scene in, trained Gaussian splat out.

    python main.py --data_dir data/plant01 --out_dir outputs/plant01

WHAT HAPPENS, IN ORDER
----------------------
  1. config.py      read settings (command-line flags override the defaults)
  2. dataset.py     load photos + COLMAP camera poses, split train/test
  3. gaussians.py   create one Gaussian per COLMAP sparse point
  4. optim.py       one Adam optimizer per parameter tensor
  5. LOOP (max_steps times):
        pick a random training photo
        renderer.py   render the Gaussians from that photo's camera
        losses.py     compare render vs. photo -> one number
        backward()    gradients for every Gaussian parameter
        optim         nudge the parameters
        densify.py    every N steps: clone / split / prune Gaussians
  6. evaluate on held-out photos (PSNR, SSIM), save side-by-side images and metrics.json
  7. export.py      splat.ply (viewer), points.ply (phenotyping), ckpt.pt
"""

from __future__ import annotations

import json
import os
import random
import time

import numpy as np
import torch
from PIL import Image

from src.config import Config
from src.dataset import ColmapDataset
from src.densify import DensifyStrategy
from src.export import save_checkpoint, save_point_cloud_ply, save_splat_ply
from src.gaussians import GaussianModel
from src.losses import photometric_loss, psnr, ssim
from src.optim import create_optimizers, update_learning_rates
from src.renderer import render


def set_seed(seed: int) -> None:
    """Make runs repeatable (same random view order, same split positions)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device(cfg: Config) -> torch.device:
    """Use the GPU when there is one. gsplat cannot run without CUDA."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if cfg.renderer == "gsplat":
        raise RuntimeError("No CUDA GPU found. gsplat needs an NVIDIA GPU. "
                           "For a tiny CPU test use --renderer reference (see README).")
    if cfg.data_device == "cuda":
        cfg.data_device = "cpu"
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, views, cfg, step, device, max_saved=5) -> dict:
    """
    Render every held-out view, report the average PSNR and SSIM, and save a few
    'render | real photo' side-by-side images so you can SEE the quality.
    Returns the mean and per-view scores (written to metrics.json by main).
    """
    if not views:
        return {}
    out_dir = os.path.join(cfg.out_dir, "renders", f"step_{step:06d}")
    os.makedirs(out_dir, exist_ok=True)
    per_view = {}
    for i, view in enumerate(views):
        view = view.to(device)
        img = render(model, view, cfg.sh_degree, cfg)["image"].clamp(0, 1)
        per_view[view.name] = {"psnr": psnr(img, view.image), "ssim": float(ssim(img, view.image))}
        if i < max_saved:
            pair = torch.cat([img, view.image], dim=1)                     # side by side
            arr = (pair.cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(out_dir, os.path.splitext(view.name)[0] + ".png"))
    mean_psnr = float(np.mean([v["psnr"] for v in per_view.values()]))
    mean_ssim = float(np.mean([v["ssim"] for v in per_view.values()]))
    print(f"[eval] step {step}: PSNR {mean_psnr:.2f} dB, SSIM {mean_ssim:.3f} on {len(views)} held-out views -> {out_dir}")
    return {"psnr": mean_psnr, "ssim": mean_ssim, "num_gaussians": model.num_gaussians, "views": per_view}


def save_metrics(history, cfg, train_views, test_views, seconds) -> None:
    """metrics.json: what the report needs from a run, without reading the log."""
    metrics = {
        "train_views": len(train_views),
        "test_views": [v.name for v in test_views],
        "train_seconds": round(seconds, 1),
        "eval": {str(step): scores for step, scores in history["eval"].items()},
    }
    with open(os.path.join(cfg.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


def save_outputs(model, step, cfg) -> None:
    out = os.path.join(cfg.out_dir, f"step_{step:06d}")
    os.makedirs(out, exist_ok=True)
    save_splat_ply(model, os.path.join(out, "splat.ply"))
    save_point_cloud_ply(model, os.path.join(out, "points.ply"))
    save_checkpoint(model, step, os.path.join(out, "ckpt.pt"))


def main(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = pick_device(cfg)
    os.makedirs(cfg.out_dir, exist_ok=True)
    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)                              # record exactly how this run was made

    # ---- 2) data -------------------------------------------------------------
    data = ColmapDataset(cfg)
    eval_views = data.test_views or data.train_views[:5]                   # no split -> sanity-check on train views

    # ---- 3) model ------------------------------------------------------------
    model = GaussianModel.from_points(data.points_xyz, data.points_rgb, cfg, device)
    print(f"[train] initialised {model.num_gaussians} Gaussians on {device}")

    # ---- 4) optimizers + densification -------------------------------------------
    optimizers = create_optimizers(model, cfg, data.scene_extent)
    strategy = DensifyStrategy(cfg, data.scene_extent, device)

    # ---- 5) the training loop ---------------------------------------------------
    history = {"loss": [], "eval": {}}
    t0 = time.time()
    for step in range(1, cfg.max_steps + 1):
        update_learning_rates(optimizers, step, cfg, data.scene_extent)

        # One random photo per step (stochastic gradient descent over views).
        view = random.choice(data.train_views).to(device)

        # Coarse-to-fine color: plain colors first, add view-dependent detail later,
        # otherwise early noise gets "explained" by wild per-angle colors.
        sh_degree = min(step // cfg.sh_degree_interval, cfg.sh_degree)

        out = render(model, view, sh_degree, cfg)
        loss, l1, ssim_val = photometric_loss(out["image"], view.image, cfg.ssim_lambda)

        strategy.before_backward(out)
        loss.backward()

        # Apply the updates, then clear the gradients for the next step.
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)

        # Densify AFTER the optimizer step: the screen-space gradients are still
        # stored in out["means2d"].grad, and changing the population now does not
        # interfere with this step's update.
        strategy.after_backward(model, optimizers, out, step, view)

        loss_value = loss.item()
        history["loss"].append(loss_value)
        if step % cfg.log_every == 0 or step == 1:
            print(f"[train] step {step:6d}/{cfg.max_steps}  loss {loss_value:.4f}  "
                  f"L1 {float(l1):.4f}  SSIM {float(ssim_val):.3f}  "
                  f"Gaussians {model.num_gaussians}  SH deg {sh_degree}  "
                  f"{time.time() - t0:.0f}s")

        # ---- 6) and 7) evaluation and export at chosen steps ----------------------
        if step in cfg.eval_steps or step == cfg.max_steps:
            history["eval"][step] = evaluate(model, eval_views, cfg, step, device)
            save_metrics(history, cfg, data.train_views, eval_views, time.time() - t0)
        if step in cfg.save_steps or step == cfg.max_steps:
            save_outputs(model, step, cfg)

    print(f"[train] done in {time.time() - t0:.0f}s, final {model.num_gaussians} Gaussians")
    return {"model": model, "history": history}

if __name__ == "__main__":
    main(Config.from_cli())
