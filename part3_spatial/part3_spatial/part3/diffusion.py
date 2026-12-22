"""Noise schedule, samplers and model loading for the pixel-space DDPM priors.

These functions are line-by-line ports of the released code
(``src/scheduler.py``, ``src/DDIM_grad_sample.py`` and ``ddpm_step`` in ``dps_recon.py``)
with the unused options removed. ``tests/test_equivalence.py`` checks that they give the
same numbers as the original functions.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch


def linear_alphas_cumprod(steps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
    """Linear beta schedule of the Google DDPM checkpoints.

    Returns (beta, alpha, alpha_cumprod) as float32 tensors, computed in float64 first
    exactly like the released ``load_scheduler('linear')``.
    """
    beta = np.linspace(beta_start, beta_end, steps)
    alpha = 1.0 - beta
    alpha_cumprod = np.cumprod(alpha)
    to_t = lambda a: torch.from_numpy(a).float()
    return to_t(beta), to_t(alpha), to_t(alpha_cumprod)


def ddim_sample(x_T: torch.Tensor, model, alpha_cumprod: torch.Tensor,
                timesteps: Sequence[int] | torch.Tensor) -> torch.Tensor:
    """Deterministic DDIM (eta = 0) from ``x_T`` through ``timesteps``, differentiable.

    With timesteps (666, 333, 0) this is the 3-step generator G(x_T) of the weak-prior
    method. The predicted x0 is clipped to [-1, 1] at every step, as in the release.
    The last step jumps to alpha_prev = 1, so the output is the final x0 prediction.
    """
    device = x_T.device
    ts = torch.as_tensor(timesteps, device=device)
    x = x_T
    for i in range(len(ts)):
        t = ts[i]
        a_t = alpha_cumprod[t]
        if i == len(ts) - 1:
            a_prev = torch.tensor(1.0, device=device)
        else:
            a_prev = alpha_cumprod[ts[i + 1]]
        eps = model(x, t).sample
        x0 = (x - (1.0 - a_t).sqrt() * eps) / a_t.sqrt()
        x0 = x0.clamp(-1.0, 1.0)
        eps = (x - a_t.sqrt() * x0) / (1.0 - a_t).sqrt()
        x = a_prev.sqrt() * x0 + (1.0 - a_prev).sqrt() * eps
    return x


def ddpm_step(eps: torch.Tensor, x_t: torch.Tensor, i: int, steps: torch.Tensor,
              beta: torch.Tensor, alpha: torch.Tensor, alpha_cumprod: torch.Tensor,
              noise: Optional[torch.Tensor]):
    """One ancestral DDPM step x_t -> x_{t-1} (posterior mean + sqrt(beta_t) noise).

    ``noise`` must be given for every step except the last. Returns (x_{t-1}, x0_hat).
    """
    t = steps[i]
    b_t, a_t, ac_t = beta[t], alpha[t], alpha_cumprod[t]
    if i == len(steps) - 1:
        ac_prev = torch.tensor(1.0, device=x_t.device)
    else:
        ac_prev = alpha_cumprod[t - 1]
    x0 = ((x_t - torch.sqrt(1.0 - ac_t) * eps) / torch.sqrt(ac_t)).clamp(-1.0, 1.0)
    mean = (torch.sqrt(ac_prev) * b_t) / (1 - ac_t) * x0 + \
           (torch.sqrt(a_t) * (1 - ac_prev)) / (1 - ac_t) * x_t
    if i != len(steps) - 1:
        mean = mean + noise * torch.sqrt(b_t)
    return mean, x0


def load_prior(repo_id: str, device: torch.device, cache_dir: Optional[str] = None):
    """Load a pretrained pixel-space DDPM UNet from Hugging Face (fp32, eval mode).

    The special id ``tiny-random`` builds a small randomly initialised UNet. It is only
    used by the CPU smoke test, which has no internet access to the real checkpoints.
    """
    from diffusers import UNet2DModel

    if repo_id == "tiny-random":
        torch.manual_seed(0)
        model = UNet2DModel(
            sample_size=256, in_channels=3, out_channels=3, layers_per_block=1,
            block_out_channels=(8, 16), norm_num_groups=4,
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
        )
    else:
        model = UNet2DModel.from_pretrained(repo_id, cache_dir=cache_dir)
    model.to(device).eval()
    for p in model.parameters():  # gradients flow to x_T only, never to the weights
        p.requires_grad_(False)
    return model
