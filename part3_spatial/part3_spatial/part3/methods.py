"""The two reconstruction methods compared in Part III.

``reconstruct_ours``  weak diffusion prior: optimise the initial noise x_T of a 3-step DDIM
                      generator with AdamOnSphere, choose the output with HoldoutTopK.
``reconstruct_dps``   Diffusion Posterior Sampling with 1000 DDPM steps (baseline).

Both follow the released ``weak_recon.py`` / ``dps_recon.py`` step for step. The only
intended differences are the measurement-noise fix and the deterministic CPU seeding
(see ``measurement.py``), and that Ours keeps only the images it may still return.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .diffusion import ddim_sample, ddpm_step
from .measurement import holdout_split, stream_generator
from .metrics import fast_psnr, to01
from .optim import AdamOnSphere


class HoldoutTopK:
    """Early-stopping rule of the paper (``SimpleHoldOutStop`` in the release).

    Keeps the K lowest validation losses seen so far. The selected iterate is the
    *latest* iteration among those K. Only images of iterations currently in the top-K
    are stored, so at most K images are held in memory. (The release stored every image
    that ever entered the top-K; the selected iterate is the same.)
    """

    def __init__(self, k: int):
        self.k = k
        self.entries: List[Tuple[float, int]] = []  # (val_loss, iteration)
        self.images: Dict[int, torch.Tensor] = {}

    def update(self, val_loss: float, iteration: int, image: torch.Tensor) -> None:
        if len(self.entries) < self.k:
            self.entries.append((val_loss, iteration))
        else:
            worst = max(range(len(self.entries)), key=lambda i: self.entries[i][0])
            if not val_loss < self.entries[worst][0]:
                return
            _, dropped = self.entries[worst]
            self.entries[worst] = (val_loss, iteration)
            self.images.pop(dropped, None)
        self.entries.sort(key=lambda e: (e[0], e[1]))
        self.images[iteration] = image.detach().clone()

    @property
    def selected_iteration(self) -> int:
        return max(it for _, it in self.entries)

    def selected_image(self) -> torch.Tensor:
        return self.images[self.selected_iteration]


def reconstruct_ours(model, ref: torch.Tensor, y: torch.Tensor, mask3: torch.Tensor,
                     alpha_cumprod: torch.Tensor, cfg: dict, seed: int, index: int,
                     device: torch.device, init: torch.Tensor | None = None,
                     split: tuple | None = None) -> dict:
    """Weak-prior reconstruction of one image.

    Args:
        model: DDPM UNet (prior). ref: ground truth in [-1, 1] (only for metrics).
        y: measurement M*(x+sigma*n). mask3: (1, 3, H, W) observation mask.
        cfg: the ``ours`` section of the config.
        init, split: test hooks only (fixed x_T and train/val masks), see tests/.
    Returns:
        dict with images ('es', 'final', 'oracle', in [-1, 1]), the selected iterations
        and per-iteration curves (train loss, validation loss, PSNR).
    """
    ref, y, mask3 = ref.to(device), y.to(device), mask3.to(device)
    if split is None:
        split = holdout_split(mask3.cpu(), cfg["holdout_train_ratio"], seed, index)
    train3, val3 = split[0].to(device), split[1].to(device)
    y_train, y_val = (train3 * y).detach(), (val3 * y).detach()

    if init is None:
        init = torch.randn(ref.shape, generator=stream_generator(seed, index, 1))
    x_T = init.clone().to(device)
    x_T.requires_grad_(True)
    radius = math.sqrt(x_T.numel())  # = sqrt(3*256*256), the released target_norm
    opt = AdamOnSphere([x_T], lr=cfg["lr"], betas=tuple(cfg["betas"]), radius=radius)
    timesteps = torch.tensor(cfg["ddim_timesteps"], device=device)
    ref01 = to01(ref)

    stopper = HoldoutTopK(cfg["holdout_top_k"])
    best_psnr, oracle_img, oracle_it = -float("inf"), None, -1
    n_iter = cfg["iters"]
    curves = np.zeros((n_iter, 3), dtype=np.float32)  # train loss, val loss, psnr

    for it in range(n_iter):
        opt.zero_grad(set_to_none=True)
        x0 = ddim_sample(x_T, model, alpha_cumprod, timesteps)
        pred = mask3 * x0
        loss = F.mse_loss(train3 * pred, y_train)
        loss.backward()
        opt.step()

        with torch.no_grad():
            # Same renormalisation as the release (a no-op for AdamOnSphere).
            x_T.mul_(radius / x_T.norm().clamp_min(1e-8))
            psnr = fast_psnr(to01(x0), ref01)
            if psnr > best_psnr:
                best_psnr, oracle_img, oracle_it = psnr, x0.detach().clone(), it
            val_loss = float(F.mse_loss(val3 * pred, y_val))
            stopper.update(val_loss, it, x0)
            curves[it] = (float(loss), val_loss, psnr)

    return {
        "es": stopper.selected_image(),
        "final": x0.detach(),
        "oracle": oracle_img,
        "es_iter": stopper.selected_iteration,
        "oracle_iter": oracle_it,
        "curves": curves,
    }


def reconstruct_dps(model, ref: torch.Tensor, y: torch.Tensor, mask3: torch.Tensor,
                    schedule: tuple, cfg: dict, seed: int, index: int,
                    device: torch.device, init: torch.Tensor | None = None,
                    step_noise=None) -> dict:
    """DPS reconstruction of one image (1000 ancestral steps with a measurement gradient).

    Args:
        schedule: (beta, alpha, alpha_cumprod) on ``device``. cfg: the ``dps`` section.
        init, step_noise: test hooks only (fixed x_1000 and a callable giving each step's noise).
    """
    beta, alpha, alpha_cumprod = schedule
    ref, y, mask3 = ref.to(device), y.to(device), mask3.to(device)
    n_steps = cfg["steps"]
    steps = torch.arange(n_steps - 1, -1, -1, dtype=torch.int32, device=device)
    g_init = stream_generator(seed, index, 1)
    g_step = stream_generator(seed, index, 3)
    x = (init.clone() if init is not None else torch.randn(ref.shape, generator=g_init)).to(device)
    if step_noise is None:
        step_noise = lambda: torch.randn(ref.shape, generator=g_step).to(device)
    curve = np.zeros(n_steps, dtype=np.float32)

    for i in range(n_steps):
        x = x.requires_grad_(True)
        eps = model(x, steps[i]).sample
        noise = step_noise() if i < n_steps - 1 else None
        x_prev, x0 = ddpm_step(eps, x, i, steps, beta, alpha, alpha_cumprod, noise)
        residual = torch.linalg.norm(y - mask3 * x0)
        grad = torch.autograd.grad(residual, x)[0]
        x = (x_prev - cfg["scale"] * grad).detach()
        curve[i] = float(residual)

    return {"final": x, "curves": curve[:, None]}
