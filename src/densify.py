"""
densify.py - Grow, split and remove Gaussians during training ("adaptive density control").

PIPELINE ROLE
-------------
COLMAP gives only a few thousand sparse points, far too few to represent leaves
and stems in detail. Gradient descent alone can only MOVE existing Gaussians;
it cannot create new ones. This module changes the POPULATION every
`refine_every` steps:

    CLONE  a small Gaussian that keeps being pushed around on screen
           -> region is under-covered; add a copy so both can spread out.
    SPLIT  a large Gaussian that keeps being pushed around
           -> one blob is too coarse; replace it with two smaller ones.
    PRUNE  Gaussians that became almost transparent (or absurdly large)
           -> they contribute nothing but cost memory and time.

Every `reset_opacity_every` steps all opacities are pushed down to near zero.
Gaussians that are genuinely needed quickly become opaque again; "floaters"
that only existed to fake something in a few views stay transparent and get
pruned. This is the main built-in defence against floaters.

HOW "BEING PUSHED AROUND" IS MEASURED
------------------------------------
After each backward pass, `means2d.grad` says how strongly the loss wants each
Gaussian's 2D screen position to move. We average its magnitude over the views
in which the Gaussian was visible. A high average means: "this Gaussian is
constantly trying to be in several places at once", i.e. it can't represent
what the photos show on its own.

Usage in the training loop:
    strategy.before_backward(render_out)        # ask PyTorch to keep means2d.grad
    loss.backward()
    strategy.after_backward(model, optimizers, render_out, step, view)
"""

from __future__ import annotations

import torch

from src.gaussians import GaussianModel, logit_float, quat_to_rotmat


class DensifyStrategy:
    def __init__(self, cfg, scene_extent: float, device):
        self.cfg = cfg
        self.extent = scene_extent
        self.device = device
        # Running statistics, one entry per Gaussian, reset after every refinement:
        self.grad2d_sum = None   # (N,) sum of screen-space gradient magnitudes
        self.vis_count = None    # (N,) number of training views in which the Gaussian was visible

    # ------------------------------------------------------------------ hooks for the training loop
    def before_backward(self, out: dict) -> None:
        # means2d is an intermediate tensor (not a leaf), so PyTorch normally throws its
        # gradient away after backward(). retain_grad() asks it to keep it for us.
        out["means2d"].retain_grad()

    @torch.no_grad()
    def after_backward(self, model: GaussianModel, optimizers: dict, out: dict, step: int, view) -> None:
        cfg = self.cfg
        if step >= cfg.refine_stop:
            return

        self._accumulate_stats(model, out, view)

        # Periodic refinement: clone/split/prune
        if step > cfg.refine_start and step % cfg.refine_every == 0:
            n_clone, n_split = self._grow(model, optimizers, step)
            n_prune = self._prune(model, optimizers, step)
            print(f"[densify] step {step}: +{n_clone} cloned, +{n_split} split, -{n_prune} pruned "
                  f"-> {model.num_gaussians} Gaussians")
            self._reset_stats(model.num_gaussians)

        # Periodic opacity reset (see module docstring)
        if step > 0 and step % cfg.reset_opacity_every == 0:
            self._reset_opacity(model, optimizers)

    # ------------------------------------------------------------------ statistics
    def _reset_stats(self, n: int) -> None:
        self.grad2d_sum = torch.zeros(n, device=self.device)
        self.vis_count = torch.zeros(n, device=self.device)

    def _accumulate_stats(self, model, out, view) -> None:
        if self.grad2d_sum is None or self.grad2d_sum.shape[0] != model.num_gaussians:
            self._reset_stats(model.num_gaussians)
        grad = out["means2d"].grad
        if grad is None:
            return
        grad = grad[0].clone()                            # (N,2) gradient in pixel units
        # Convert to "normalised screen" units so the threshold does not depend on
        # image resolution (same normalisation as gsplat's DefaultStrategy).
        grad[:, 0] *= view.width / 2.0
        grad[:, 1] *= view.height / 2.0
        visible = out["radii"][0] > 0                     # only count views where it was on screen
        self.grad2d_sum[visible] += grad[visible].norm(dim=-1)
        self.vis_count[visible] += 1

    # ------------------------------------------------------------------ grow (clone + split)
    def _grow(self, model, optimizers, step):
        cfg = self.cfg
        avg_grad = self.grad2d_sum / self.vis_count.clamp_min(1)   # (N,) average push per Gaussian
        struggling = avg_grad > cfg.grow_grad2d
        is_small = model.scales.max(dim=-1).values <= cfg.grow_scale3d * self.extent

        # Respect the memory cap: if there are too many candidates, keep the ones
        # with the largest gradients (they matter most). Each split adds 1 net Gaussian.
        if cfg.max_gaussians > 0:
            budget = cfg.max_gaussians - model.num_gaussians
            cand = struggling.nonzero().squeeze(1)
            if budget <= 0:
                return 0, 0
            if cand.numel() > budget:
                keep = cand[torch.topk(avg_grad[cand], budget).indices]
                struggling = torch.zeros_like(struggling)
                struggling[keep] = True

        clone_mask = struggling & is_small
        split_mask = struggling & ~is_small

        n_clone = int(clone_mask.sum())
        if n_clone > 0:
            self._clone(model, optimizers, clone_mask)
            # The clones were appended at the end; they must not also be split.
            split_mask = torch.cat([split_mask, torch.zeros(n_clone, dtype=torch.bool, device=self.device)])

        n_split = int(split_mask.sum())
        if n_split > 0:
            self._split(model, optimizers, split_mask)
        return n_clone, n_split

    def _clone(self, model, optimizers, mask):
        """Append an exact copy of every selected Gaussian. The copies start at
        the same place but receive different gradients from now on and drift apart."""
        idx = mask.nonzero().squeeze(1)
        _resize_params(
            model, optimizers,
            param_fn=lambda name, p: torch.cat([p, p[idx]]),
            state_fn=lambda name, v: torch.cat([v, torch.zeros_like(v[idx])]),  # fresh Adam memory for new rows
        )

    def _split(self, model, optimizers, mask):
        """Replace every selected Gaussian by 2 smaller ones placed inside it."""
        idx = mask.nonzero().squeeze(1)
        M = idx.numel()
        scales = model.scales[idx]                                     # (M,3) actual sizes
        R = quat_to_rotmat(model.params["quats"][idx])                 # (M,3,3)
        # Sample 2 random points inside the parent's ellipsoid (in its own rotated frame).
        local = torch.randn(2, M, 3, device=self.device) * scales      # (2,M,3)
        offsets = torch.einsum("mij,bmj->bmi", R, local)               # rotate into world frame
        new_values = {
            "means": (model.means[idx] + offsets).reshape(-1, 3),
            # 1.6 is the factor used in the 3DGS paper: two children each ~1/1.6 the size.
            "scales": torch.log(scales / 1.6).repeat(2, 1),
        }
        for name in ("quats", "opacities", "sh0", "shN"):
            p = model.params[name][idx]
            new_values[name] = p.repeat(2, *([1] * (p.dim() - 1)))      # children inherit the rest

        keep = ~mask
        _resize_params(
            model, optimizers,
            param_fn=lambda name, p: torch.cat([p[keep], new_values[name]]),
            state_fn=lambda name, v: torch.cat([v[keep], torch.zeros((2 * M, *v.shape[1:]), device=v.device)]),
        )

    # ------------------------------------------------------------------ prune
    def _prune(self, model, optimizers, step):
        cfg = self.cfg
        prune = model.opacities < cfg.prune_opacity                    # nearly invisible
        if step > cfg.reset_opacity_every:
            # Huge Gaussians are usually background smears or floaters. Only checked
            # after the first opacity reset, so early coarse blobs get a chance to shrink.
            prune |= model.scales.max(dim=-1).values > cfg.prune_scale3d * self.extent
        n = int(prune.sum())
        if n > 0 and n < model.num_gaussians:   # never delete everything
            keep = ~prune
            _resize_params(model, optimizers,
                           param_fn=lambda name, p: p[keep],
                           state_fn=lambda name, v: v[keep])
            return n
        return 0

    # ------------------------------------------------------------------ opacity reset
    def _reset_opacity(self, model, optimizers):
        # Cap every opacity at 2x the prune threshold (0.01 by default). Stored as logit.
        cap = logit_float(self.cfg.prune_opacity * 2.0)
        _resize_params(
            model, optimizers,
            param_fn=lambda name, p: p.clamp_max(cap) if name == "opacities" else p,
            state_fn=lambda name, v: torch.zeros_like(v) if name == "opacities" else v,
            names=["opacities"],
        )
        print(f"[densify] opacity reset ({model.num_gaussians} Gaussians)")


# ============================================================================
# The fiddly part: changing the number of rows in a tensor that an Adam
# optimizer is tracking. Adam stores, per parameter, two running averages
# ("exp_avg" and "exp_avg_sq") with exactly the parameter's shape. If we
# add/remove rows in the parameter we must do the same in those buffers,
# otherwise the next optimizer.step() crashes or applies the wrong memory to
# the wrong Gaussian.
# ============================================================================
def _resize_params(model, optimizers, param_fn, state_fn, names=None):
    """
    param_fn(name, old_tensor)  -> new tensor for that parameter
    state_fn(name, old_buffer)  -> new Adam buffer (exp_avg / exp_avg_sq), same row change
    names                       -> which parameters to touch (default: all)
    """
    for name in (names or list(model.params.keys())):
        old = model.params[name]
        new = torch.nn.Parameter(param_fn(name, old.data))
        opt = optimizers[name]
        state = opt.state.pop(old, {})                  # Adam memory is keyed by the tensor object
        for key, value in state.items():
            if key != "step":                           # 'step' is a scalar counter, keep as is
                state[key] = state_fn(name, value)
        opt.param_groups[0]["params"] = [new]           # point the optimizer at the new tensor
        if state:
            opt.state[new] = state
        model.params[name] = new                        # and the model too
