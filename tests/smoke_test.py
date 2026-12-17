"""
smoke_test.py - Check that every part of the pipeline works, on a CPU, in ~1-2 minutes.

    python tests/smoke_test.py

Tests, in pipeline order:
  1. COLMAP reading: text and binary models give the same cameras/poses/points.
  2. Renderer: gradients flow back to every Gaussian parameter.
  3. Densification: clone/split/prune keep model tensors and Adam memory in sync.
  4. Training: a short run on the synthetic plant clearly lowers the loss and
     reaches a reasonable PSNR on held-out views.
  5. Export: the .ply files can be read back with the expected number of points.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

from src.colmap_io import read_colmap_model  # noqa: E402
from src.config import Config  # noqa: E402
from src.dataset import ColmapDataset  # noqa: E402
from src.densify import DensifyStrategy  # noqa: E402
from src.gaussians import GaussianModel  # noqa: E402
from src.losses import photometric_loss  # noqa: E402
from src.optim import create_optimizers  # noqa: E402
from src.renderer import render  # noqa: E402
from main import main as train  # noqa: E402

from make_synthetic_scene import main as make_scene  # noqa: E402


def small_cfg(data_dir, out_dir, **kw) -> Config:
    """Settings scaled down for 64x64 images and a CPU."""
    base = dict(data_dir=data_dir, out_dir=out_dir, renderer="reference", data_device="cpu",
                max_steps=600, log_every=100, eval_steps=(600,), save_steps=(600,),
                sh_degree=1, sh_degree_interval=200, test_every=6,
                refine_start=100, refine_stop=450, refine_every=50, reset_opacity_every=300,
                max_gaussians=1500)
    base.update(kw)
    return Config(**base)


def test_colmap_io(tmp):
    make_scene(os.path.join(tmp, "txt"), n_views=8, binary=False)
    make_scene(os.path.join(tmp, "bin"), n_views=8, binary=True)
    ct, it, xt, rt = read_colmap_model(os.path.join(tmp, "txt", "sparse", "0"))
    cb, ib, xb, rb = read_colmap_model(os.path.join(tmp, "bin", "sparse", "0"))
    assert ct[1].intrinsics() == cb[1].intrinsics()
    assert len(it) == len(ib) == 8
    for k in it:
        assert it[k].name == ib[k].name
        assert np.allclose(it[k].world_to_camera(), ib[k].world_to_camera(), atol=1e-6)
    assert np.allclose(xt, xb, atol=1e-6) and (rt == rb).all()
    print("PASS 1  COLMAP text and binary readers agree")


def test_gradients(tmp):
    cfg = small_cfg(os.path.join(tmp, "bin"), os.path.join(tmp, "o"))
    data = ColmapDataset(cfg)
    model = GaussianModel.from_points(data.points_xyz, data.points_rgb, cfg, "cpu")
    view = data.train_views[0]
    out = render(model, view, 1, cfg, return_depth=True)
    out["means2d"].retain_grad()
    loss, _, _ = photometric_loss(out["image"], view.image, cfg.ssim_lambda)
    loss.backward()
    for name, p in model.params.items():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        # Skipped: shN (degree-1 uses only part of it) and quats (all Gaussians start as
        # spheres, and rotating a sphere changes nothing, so its gradient is exactly 0 at init).
        if name not in ("shN", "quats"):
            assert p.grad.abs().sum() > 0, f"no gradient reached {name}"
    assert out["means2d"].grad is not None and out["depth"].shape == (view.height, view.width, 1)
    print("PASS 2  gradients reach every Gaussian parameter; depth renders")


def test_densify_consistency(tmp):
    cfg = small_cfg(os.path.join(tmp, "bin"), os.path.join(tmp, "o"), grow_grad2d=0.0)  # force growth
    data = ColmapDataset(cfg)
    model = GaussianModel.from_points(data.points_xyz, data.points_rgb, cfg, "cpu")
    opts = create_optimizers(model, cfg, data.scene_extent)
    strat = DensifyStrategy(cfg, data.scene_extent, "cpu")
    n0 = model.num_gaussians
    # Run until just past the first refinement step (first one is the first multiple
    # of refine_every after refine_start).
    for step in range(1, cfg.refine_start + cfg.refine_every + 1):
        view = data.train_views[step % len(data.train_views)]
        out = render(model, view, 0, cfg)
        loss, _, _ = photometric_loss(out["image"], view.image, cfg.ssim_lambda)
        strat.before_backward(out)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        strat.after_backward(model, opts, out, step, view)
    n1 = model.num_gaussians
    assert n1 > n0, "growth was forced but nothing was added"
    for name, o in opts.items():
        p = o.param_groups[0]["params"][0]
        assert p is model.params[name], f"optimizer for {name} lost track of its tensor"
        assert p.shape[0] == n1, name
        for key in ("exp_avg", "exp_avg_sq"):
            assert o.state[p][key].shape == p.shape, f"Adam buffer {key} of {name} out of sync"
    # One more step on the resized model must work
    out = render(model, data.train_views[0], 0, cfg)
    photometric_loss(out["image"], data.train_views[0].image, 0.2)[0].backward()
    for o in opts.values():
        o.step()
    print(f"PASS 3  densification kept tensors and Adam state in sync ({n0} -> {n1} Gaussians)")


def test_training_and_export(tmp):
    data_dir = os.path.join(tmp, "plant")
    make_scene(data_dir, n_views=24, binary=True)
    out_dir = os.path.join(tmp, "run")
    result = train(small_cfg(data_dir, out_dir))
    losses = result["history"]["loss"]
    first, last = np.mean(losses[:20]), np.mean(losses[-50:])
    p = result["history"]["eval"][600]["psnr"]
    print(f"        loss {first:.4f} -> {last:.4f}, held-out PSNR {p:.2f} dB")
    assert last < 0.5 * first, "loss did not drop enough"
    assert p > 18.0, "held-out PSNR unexpectedly low"

    step_dir = os.path.join(out_dir, "step_000600")
    for f in ("splat.ply", "points.ply", "ckpt.pt"):
        assert os.path.exists(os.path.join(step_dir, f)), f
    with open(os.path.join(step_dir, "splat.ply"), "rb") as fh:
        header = fh.read(4000).split(b"end_header")[0].decode()
    n = int([l for l in header.splitlines() if l.startswith("element vertex")][0].split()[-1])
    assert n == result["model"].num_gaussians
    assert "f_rest_8" in header and "f_rest_9" not in header   # degree 1 -> 3 rest coeffs x 3 channels
    assert os.path.exists(os.path.join(out_dir, "renders", "step_000600"))
    with open(os.path.join(out_dir, "metrics.json")) as fh:
        metrics = json.load(fh)
    assert 0 < metrics["eval"]["600"]["ssim"] <= 1 and len(metrics["eval"]["600"]["views"]) == len(metrics["test_views"])
    print("PASS 4  training lowers the loss and generalises to held-out views")
    print("PASS 5  splat.ply / points.ply / ckpt.pt exported")


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="gs_smoke_")
    try:
        torch.manual_seed(0)
        test_colmap_io(tmp)
        test_gradients(tmp)
        test_densify_consistency(tmp)
        test_training_and_export(tmp)
        print("\nAll smoke tests passed.")
    finally:
        if "--keep" not in sys.argv:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print(f"outputs kept in {tmp}")
