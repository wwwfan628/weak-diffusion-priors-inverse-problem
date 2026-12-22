"""Deterministic images, seeds and measurements.

All random numbers come from CPU ``torch.Generator`` objects seeded from
(base seed, image index, stream). That makes every draw identical on any GPU model,
any number of GPUs and any run order, and identical across methods and priors:

* stream 0: measurement noise n            (same for every method, prior and mask)
* stream 1: initial point (x_T for Ours, x_1000 for DPS)
* stream 2: HoldoutTopK train/validation split of the observed pixels (Ours)
* stream 3: per-step DPS noise

The measurement model is  y = M * (x + sigma * n).  The noise is masked too, so
unobserved pixels are exactly 0. (The released code added noise *after* masking, which
put noise into unobserved pixels; for DPS that inflated ||y - A(x0)|| and shrank its late
gradient steps. See the README, "Bugs found and fixed".)
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from PIL import Image


def stream_generator(seed: int, index: int, stream: int) -> torch.Generator:
    """CPU generator for one (image, stream) pair."""
    state = np.random.SeedSequence([seed, index, stream]).generate_state(2, dtype=np.uint64)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(state[0] % (2**63 - 1)))
    return g


def load_image(path, size: int) -> torch.Tensor:
    """Read an RGB image as a (1, 3, H, W) float32 tensor in [-1, 1] (CPU).

    Same transform as the released code: ToTensor then Normalize(0.5, 0.5).
    Images must already be size x size (Part I prepared them at 256 x 256).
    """
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        raise ValueError(f"{path} is {img.size}, expected {size}x{size}. Resize the dataset first.")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return (x - 0.5) / 0.5


def make_measurement(x: torch.Tensor, mask: np.ndarray, sigma: float, seed: int, index: int):
    """Return (y, M3): the noisy masked measurement and the 3-channel float mask (CPU)."""
    m = torch.from_numpy(mask.astype(np.float32))[None, None].expand(1, x.shape[1], *mask.shape)
    m = m.contiguous()
    noise = torch.randn(x.shape, generator=stream_generator(seed, index, 0))
    y = m * (x + sigma * noise)
    return y, m


def holdout_split(mask3: torch.Tensor, train_ratio: float, seed: int, index: int):
    """Split the observed pixels into train / validation masks (both (1, 3, H, W), CPU).

    Each observed pixel goes to the training set with probability ``train_ratio``
    (Bernoulli, as in the released code); the split is shared by the 3 channels.
    """
    observed = mask3[:, :1]
    draw = torch.rand(observed.shape, generator=stream_generator(seed, index, 2))
    train = ((draw < train_ratio).float() * observed)
    val = (observed - train).clamp(min=0.0)
    if val.sum() == 0 or train.sum() == 0:
        raise RuntimeError("holdout split produced an empty train or validation set")
    c = mask3.shape[1]
    return train.expand(-1, c, -1, -1).contiguous(), val.expand(-1, c, -1, -1).contiguous()


def tensor_hash(t: torch.Tensor) -> str:
    """Short SHA-1 of a tensor's bytes, used to prove all methods saw the same y."""
    return hashlib.sha1(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]
