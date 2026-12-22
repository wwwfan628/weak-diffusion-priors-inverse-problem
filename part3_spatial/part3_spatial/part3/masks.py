"""Exact-count observation masks and their geometric coverage features.

Every mask family is built the same way: draw a *priority map* over the pixels and
keep the ``k = round(rho * H * W)`` pixels with the highest priority. That gives every
family exactly the same number of observed pixels, so any difference in reconstruction
quality comes from *where* the pixels are, not *how many* there are.

A mask is a boolean array of shape (H, W); True means "observed".

Masks depend only on (seed, family, ratio, image index), not on the dataset or the
prior. So image 7 of CelebA and image 7 of Bedroom get the same mask, and every method
and prior sees exactly the same mask for a given image.
"""

from __future__ import annotations

import re
import zlib
from typing import Dict, Tuple

import numpy as np
from scipy import ndimage

FAMILY_PATTERN = re.compile(r"^(random|lattice|stripes|border|blob(\d+(?:\.\d+)?))$")


def parse_family(name: str) -> Tuple[str, float | None]:
    """Split a family name into (kind, parameter). 'blob8' -> ('blob', 8.0)."""
    m = FAMILY_PATTERN.match(name)
    if not m:
        raise ValueError(
            f"unknown mask family '{name}'. Use random, lattice, stripes, border or blob<sigma>."
        )
    if name.startswith("blob"):
        return "blob", float(m.group(2))
    return name, None


def mask_rng(seed: int, family: str, ratio: float, index: int) -> np.random.Generator:
    """Deterministic generator for one mask (stable across machines and Python versions)."""
    fam_id = zlib.crc32(family.encode("utf-8"))
    return np.random.default_rng([seed, fam_id, int(round(ratio * 1_000_000)), index])


def n_observed(ratio: float, h: int, w: int) -> int:
    return int(round(ratio * h * w))


def _top_k(priority: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of the k largest entries of ``priority`` (ties broken by position)."""
    flat = priority.ravel()
    keep = np.argpartition(-flat, k - 1)[:k]
    mask = np.zeros(flat.shape, dtype=bool)
    mask[keep] = True
    return mask.reshape(priority.shape)


def _priority(kind: str, param: float | None, ratio: float, h: int, w: int,
              rng: np.random.Generator, stripe_height: int) -> np.ndarray:
    u = rng.random((h, w))  # tie-breaker / pure randomness, always drawn first
    if kind == "random":
        return u

    if kind == "lattice":
        stride = max(1, int(round(1.0 / np.sqrt(ratio))))
        oy, ox = rng.integers(0, stride, size=2)
        yy, xx = np.mgrid[0:h, 0:w]
        on_grid = ((yy - oy) % stride == 0) & ((xx - ox) % stride == 0)
        # Grid points first; if the grid has more than k points a random subset is kept,
        # if it has fewer, the remaining pixels are filled at random (<2% for rho=1/4, 1/9).
        return on_grid.astype(np.float64) * 2.0 + u

    if kind == "blob":
        field = rng.standard_normal((h, w))
        smooth = ndimage.gaussian_filter(field, sigma=param, mode="reflect")
        return smooth + 1e-9 * u

    if kind == "stripes":
        n_bands = int(np.ceil(h / stripe_height))
        band_rank = rng.permutation(n_bands).astype(np.float64)  # random band order
        rows = np.arange(h)
        band_of_row = rows // stripe_height
        # Within a band, earlier rows / columns first, so a partially filled last band is
        # one contiguous run of pixels rather than scattered dots.
        within = (rows % stripe_height)[:, None] * w + np.arange(w)[None, :]
        within = within / float(stripe_height * w)  # in [0, 1)
        return band_rank[band_of_row][:, None] + (1.0 - within) * 0.999

    if kind == "border":
        yy, xx = np.mgrid[0:h, 0:w]
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        cheb = np.maximum(np.abs(yy - cy) / (h / 2.0), np.abs(xx - cx) / (w / 2.0))
        return cheb + 1e-6 * u  # outermost pixels first -> one central hole

    raise ValueError(kind)


def make_mask(family: str, ratio: float, index: int, seed: int,
              h: int = 256, w: int = 256, stripe_height: int = 8) -> np.ndarray:
    """Build one mask with exactly ``round(ratio*h*w)`` observed pixels."""
    kind, param = parse_family(family)
    rng = mask_rng(seed, family, ratio, index)
    k = n_observed(ratio, h, w)
    pri = _priority(kind, param, ratio, h, w, rng, stripe_height)
    mask = _top_k(pri, k)
    assert int(mask.sum()) == k
    return mask


def coverage_features(mask: np.ndarray) -> Dict[str, float]:
    """Geometric features of a mask used in the analysis.

    D_mean, D_p95, D_max: distance (pixels) from each *unobserved* pixel to the nearest
    observed pixel, averaged / 95th percentile / maximum. Larger = bigger holes.
    n_holes: number of 4-connected unobserved regions.
    """
    missing = ~mask
    dist = ndimage.distance_transform_edt(missing)  # 0 on observed pixels
    d = dist[missing]
    _, n_holes = ndimage.label(missing)
    return {
        "rho_actual": float(mask.mean()),
        "D_mean": float(d.mean()) if d.size else 0.0,
        "D_p95": float(np.percentile(d, 95)) if d.size else 0.0,
        "D_max": float(d.max()) if d.size else 0.0,
        "n_holes": int(n_holes),
    }


def save_mask(path, mask: np.ndarray) -> None:
    """Store a mask compactly (bit-packed, ~8 KB for 256x256)."""
    np.savez_compressed(path, bits=np.packbits(mask.ravel()), shape=np.array(mask.shape))


def load_mask(path) -> np.ndarray:
    with np.load(path) as z:
        shape = tuple(int(s) for s in z["shape"])
        return np.unpackbits(z["bits"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
