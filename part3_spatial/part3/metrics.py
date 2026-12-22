"""Image quality metrics, computed exactly as in Part I.

PSNR ('psnr'), colour SSIM ('ssimc') and LPIPS-VGG ('lpips-vgg') from pyiqa, on RGB
images in [0, 1]. LPIPS can be switched off (``metrics.lpips: false``) on machines
that cannot download the VGG weights; PSNR and SSIM need no download.
"""

from __future__ import annotations

from typing import Dict

import torch


def to01(x: torch.Tensor) -> torch.Tensor:
    """Map an image from [-1, 1] to [0, 1] and clip."""
    return ((x + 1.0) / 2.0).clamp(0.0, 1.0)


def fast_psnr(x01: torch.Tensor, ref01: torch.Tensor) -> float:
    """PSNR on [0, 1] RGB (no Y channel), used every iteration to track the oracle iterate."""
    mse = torch.mean((x01 - ref01) ** 2)
    return float(10.0 * torch.log10(1.0 / mse.clamp_min(1e-12)))


class Metrics:
    """Holds the pyiqa metric networks on one device."""

    def __init__(self, device: torch.device, use_lpips: bool = True):
        import pyiqa

        self.psnr = pyiqa.create_metric("psnr", device=device)
        self.ssim = pyiqa.create_metric("ssimc", device=device)
        self.lpips = pyiqa.create_metric("lpips-vgg", device=device) if use_lpips else None

    @torch.no_grad()
    def __call__(self, x01: torch.Tensor, ref01: torch.Tensor, prefix: str) -> Dict[str, float]:
        out = {
            f"{prefix}_psnr": float(self.psnr(x01, ref01).item()),
            f"{prefix}_ssim": float(self.ssim(x01, ref01).item()),
        }
        out[f"{prefix}_lpips"] = float(self.lpips(x01, ref01).item()) if self.lpips else float("nan")
        return out
