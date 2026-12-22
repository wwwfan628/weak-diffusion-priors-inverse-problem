"""Check that the Part III code reproduces the released code exactly.

Needs a checkout of the project repository (the one with weak_recon.py). Point to it with
the UPSTREAM_REPO environment variable; the tests are skipped otherwise:

    UPSTREAM_REPO=/path/to/weak-diffusion-priors-inverse-problem python -m pytest tests -q

A tiny randomly initialised UNet is used, so no checkpoint download is needed.
Both implementations are fed the same random numbers (drawn in the order the released
code draws them from the global RNG) and must return the same images.
"""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG))
UP = os.environ.get("UPSTREAM_REPO")
pytestmark = pytest.mark.skipif(not UP or not (Path(UP) / "weak_recon.py").exists(),
                                reason="set UPSTREAM_REPO to the project repository")

from part3.diffusion import ddim_sample, ddpm_step, linear_alphas_cumprod, load_prior  # noqa: E402
from part3.masks import make_mask  # noqa: E402
from part3.methods import HoldoutTopK, reconstruct_dps, reconstruct_ours  # noqa: E402

SEED = 42
DEV = torch.device("cpu")


@pytest.fixture(scope="module")
def upstream():
    sys.path.insert(0, UP)
    cwd = os.getcwd()
    os.chdir(UP)
    mods = {n: importlib.import_module(n) for n in ["weak_recon", "dps_recon", "util.early_stop",
                                                     "src.DDIM_grad_sample", "src.image_operator"]}
    os.chdir(cwd)
    return mods


@pytest.fixture(scope="module")
def model():
    return load_prior("tiny-random", DEV)


class _Zero:
    def __call__(self, a, b):
        return torch.tensor(0.0)


def _image(up):
    p = Path(UP) / "data" / "celeba" / "00000.png"
    from setup import pil_to_tensor  # upstream helper
    from PIL import Image
    return p, pil_to_tensor(Image.open(p).convert("RGB"), DEV)


def test_ddim_matches(upstream, model):
    _, _, ac = linear_alphas_cumprod()
    torch.manual_seed(0)
    x = torch.randn(1, 3, 256, 256)
    ts = torch.tensor([666, 333, 0])
    ref, _, _ = upstream["src.DDIM_grad_sample"].DDIM_sampling(
        x_t=x, model=model, total_steps=1000, inference_steps=3, device=DEV, verbose=False,
        enable_grad=False, ext_ddim_steps=ts)
    with torch.no_grad():
        mine = ddim_sample(x, model, ac, ts)
    assert torch.equal(ref, mine)


def test_holdout_topk_selects_same_iteration(upstream):
    rng = np.random.default_rng(0)
    for trial in range(20):
        losses = rng.random(300) * np.linspace(1, 0.2, 300) + rng.random(300) * 0.1
        up = upstream["util.early_stop"].SimpleHoldOutStop(patience=1000, best_k=10)
        mine = HoldoutTopK(10)
        for it, l in enumerate(losses):
            up.update(float(l), it)
            mine.update(float(l), it, torch.zeros(1))
        assert up.best_epoch == mine.selected_iteration
        assert mine.selected_iteration in mine.images and len(mine.images) <= 10


def test_ours_matches_weak_recon(upstream, model, tmp_path):
    wr = upstream["weak_recon"]
    io = upstream["src.image_operator"]
    path, ref = _image(upstream)
    mask = make_mask("blob8", 0.25, 0, SEED)
    m3 = torch.from_numpy(mask.astype(np.float32))[None, None].repeat(1, 3, 1, 1)
    iters, k = 12, 4
    import pyiqa
    psnr, ssim = pyiqa.create_metric("psnr", device=DEV), pyiqa.create_metric("ssimc", device=DEV)
    up_metrics = wr.process_image(
        path, model, io.InpaintingOperator(device=DEV), io.GaussianNoise(sigma=0.01), m3, DEV,
        tmp_path / "es.npy", tmp_path / "ps.npy", tmp_path / "meas.npy", True, _Zero(), psnr, ssim,
        iters, "AdamOnSphere", 0.02, 0.9, 0.999, "normalize", "holdout_simple", k, 0.9,
        process_save_path=tmp_path / "proc", save_process=False, seed=SEED)
    up_es = np.load(tmp_path / "es.npy")

    # Replay the released code's global-RNG draws: noise, x_T, holdout split.
    wr.set_seed(SEED)
    noise = torch.randn(1, 3, 256, 256)
    x_T = torch.randn(1, 3, 256, 256)
    draw = torch.rand(1, 256, 256)
    avail = m3[0, 0:1]
    train = ((draw < 0.9) * avail).float()
    val = (avail - train).clamp(min=0.0)
    split = (train.expand(3, -1, -1)[None].contiguous(), val.expand(3, -1, -1)[None].contiguous())
    y = m3 * ref + 0.01 * noise  # released measurement (noise also on unobserved pixels)
    cfg = {"iters": iters, "lr": 0.02, "betas": [0.9, 0.999], "ddim_timesteps": [666, 333, 0],
           "holdout_train_ratio": 0.9, "holdout_top_k": k}
    _, _, ac = linear_alphas_cumprod()
    out = reconstruct_ours(model, ref, y, m3, ac, cfg, SEED, 0, DEV, init=x_T, split=split)
    mine_es = ((out["es"] + 1) / 2).clamp(0, 1).numpy()
    assert np.abs(mine_es - up_es).max() < 1e-6
    assert int(up_metrics["stopped_epoch"]) == out["es_iter"]


def test_dps_matches_dps_recon(upstream, model, tmp_path, monkeypatch):
    dr = upstream["dps_recon"]
    io = upstream["src.image_operator"]
    # The released DPS always runs 1000 steps; a 64x64 copy keeps that fast on a CPU.
    from PIL import Image
    from setup import pil_to_tensor
    src, _ = _image(upstream)
    path = tmp_path / "small.png"
    Image.open(src).convert("RGB").resize((64, 64), Image.BICUBIC).save(path)
    ref = pil_to_tensor(Image.open(path).convert("RGB"), DEV)
    mask = make_mask("random", 0.25, 0, SEED, 64, 64)
    m3 = torch.from_numpy(mask.astype(np.float32))[None, None].repeat(1, 3, 1, 1)
    n = 1000  # the released DPS always runs 1000 steps
    beta, alpha, ac = linear_alphas_cumprod()
    steps_up = torch.tensor(list(reversed(range(n))), dtype=torch.int32)
    import pyiqa
    psnr, ssim = pyiqa.create_metric("psnr", device=DEV), pyiqa.create_metric("ssimc", device=DEV)
    dr.process_image(path, model, io.InpaintingOperator(device=DEV), io.GaussianNoise(sigma=0.01), m3,
                     {"dps_algo": {"scale": 0.5}}, DEV, tmp_path / "r.npy", tmp_path / "m.npy",
                     beta, alpha, ac, steps_up, True, _Zero(), psnr, ssim, SEED)
    up = np.load(tmp_path / "r.npy")

    dr.set_seed(SEED)
    noise = torch.randn(1, 3, 64, 64)
    init = torch.randn(1, 3, 64, 64)
    y = m3 * ref + 0.01 * noise
    out = reconstruct_dps(model, ref, y, m3, (beta, alpha, ac), {"steps": n, "scale": 0.5}, SEED, 0,
                          DEV, init=init, step_noise=lambda: torch.randn(1, 3, 64, 64))
    mine = ((out["final"] + 1) / 2).clamp(0, 1).numpy()
    assert np.abs(mine - up).max() < 1e-5
