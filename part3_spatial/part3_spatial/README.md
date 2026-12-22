# Part III: does the layout of observed pixels matter for weak diffusion priors?

FDD3610 HT26, Group 6. Extension of the reproduction of *Weak Diffusion Priors Can Still
Achieve Strong Inverse-Problem Performance* (Jia et al., ICML 2026).

**Question.** Part I used i.i.d. random inpainting masks only. Here we keep the share of
observed pixels fixed and change only *where* they are. If reconstruction quality changes,
measurement density alone does not predict when a weak prior works.

This folder is self-contained: it carries its own copy of the method code, checked against
the released code by `tests/test_equivalence.py`. It runs on any Linux machine with one or
more NVIDIA GPUs (no SLURM needed), and also under SLURM.

---

## 1. Quick start

```bash
# 1. environment (Python 3.10-3.13). RTX 50xx (Blackwell) needs PyTorch >= 2.7 built for CUDA 12.8+
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. check the whole pipeline on the CPU (2-5 minutes, no downloads, no GPU)
python run.py smoke-test

# 3. point config.yaml at the data (same folders as Part I), then
python run.py make-masks              # all masks + masks/features.csv, seconds on CPU
python run.py pilot                   # 5 CelebA images x every condition (~140 tasks)
python run.py status --pilot          # time per image, peak GPU memory, projected worker-hours (= GPU-hours with 1 worker per GPU)
python run.py run                     # full grid on every GPU of this machine
python run.py status                  # progress at any time
python run.py analyze                 # statistics, figures, REPORT.md
```

Everything is **resumable**: stop at any time (Ctrl-C, crash, job time limit) and run the same
command again; finished images are skipped.

### Data

`paths.data_root` must contain one folder per dataset with 256x256 RGB images:

```
data_paper/
├── celeba/    00000.png ... (CelebA-HQ, as prepared in Part I)
└── bedroom/   00000.png ... (LSUN Bedroom, as prepared in Part I)
```

The first `n_images` files in name order are used (50 by default, the same images as
the Part I ablation).

**Where the images come from.** The GitHub repo holds only 3 sample images per dataset;
the real test sets are not in git. Options, best first (details in `prepare_data.py`):

1. Copy Part I's prepared folder from Berzelius,
   `/home/x_yiflu/dataset/Datasets/data_paper/` (ask Yifan). Same images as Part I.
2. `python prepare_data.py hf --name celeba --hf-dataset korexyz/celeba-hq-256x256` (and the
   same for an LSUN bedroom dataset). Draws 100 images with seed 42 like Part I, but Part I's
   selection code was not saved, so the images will probably differ from Part I's.
3. `python prepare_data.py folder --name bedroom --src /path/to/images` for any local images.
 The DDPM checkpoints (`google/ddpm-ema-*-256`, ~450 MB each)
download from Hugging Face on first use. On a machine without internet, download them
once elsewhere and set `paths.hf_cache`. LPIPS needs the VGG/LPIPS weights, which pyiqa
downloads on first use; set `metrics.lpips: false` if that is impossible.

### Using several GPUs or servers

| Situation | Command |
|---|---|
| All GPUs of one machine | `python run.py run` |
| Some GPUs | `python run.py run --gpus 0,1,3` |
| Two workers per GPU (32 GB+ cards) | `python run.py run --workers-per-gpu 2` |
| Several servers, **shared** filesystem | run `python run.py run` on each server, same `output_root` |
| Several servers, **no** shared filesystem | `--shard 0/3`, `--shard 1/3`, `--shard 2/3` on the three servers, then copy every `part3_results/results/` into one folder and run `analyze` |
| SLURM | see `slurm_example.sh` |

Work is split per image, so any number of GPUs is used fully. Workers coordinate through
atomic claim files in `output_root/claims/`, so no scheduler is needed.

### GPU requirements

One GPU per worker, any NVIDIA card with **at least 12 GB** (16 GB+ recommended). This is
an estimate; `status --pilot` prints the measured peak memory. Everything runs in fp32 at
batch size 1. Ours back-propagates through three UNet passes per step (about 8-12 GB),
DPS through one (about 4-6 GB). An RTX 3090/4090/5090 runs everything. The A100 runs of
Part I took at most 4.8 min per image; expect 1-2x that on consumer cards.

---

## 2. Experiment design

| Factor | Levels |
|---|---|
| Observation ratio rho | 1/4 and 1/9 |
| Mask family (7) | random, lattice, blob2, blob8, blob32, stripes, border |
| Dataset | CelebA-HQ, LSUN Bedroom (50 images each) |
| Prior | Ours: in-domain and the other domain's prior; DPS: in-domain only |
| Methods | Ours (weak prior, 3-step DDIM, AdamOnSphere, HoldoutTopK) and DPS (1000 steps) |

That gives 2 x 7 x 2 x 2 x 50 = **2,800** Ours and 2 x 7 x 2 x 50 = **1,400** DPS
reconstructions, 4,200 in total.

**Every mask observes exactly round(rho x 256 x 256) pixels** (16,384 or 7,282). Each mask
family is "the top-k pixels of a priority map":

| Family | Priority map | What it tests |
|---|---|---|
| `random` | uniform noise | Part I baseline, best case for spread |
| `lattice` | regular grid (stride 2 or 3, random offset) first | even coverage without randomness |
| `blob<s>` | Gaussian random field smoothed with sigma = s px | **clustering scale**: s = 2, 8, 32 |
| `stripes` | random order of 8-px horizontal bands | structured, anisotropic holes |
| `border` | distance from the centre | one large central hole (worst case) |

`random -> blob2 -> blob8 -> blob32` is the key series: ratio fixed, clustering increasing.
The mean distance from a missing pixel to its nearest observed pixel (D_mean) grows from
about 1.2 px to 42 px at rho = 1/4, and from 1.6 to 64 px at rho = 1/9 (see
`masks/features.csv`).

Masks depend only on (seed, family, ratio, image index), so every method, prior and dataset
sees the same mask for image i. The measurement noise depends only on the image index, so
all conditions are *paired*. The analysis checks this with hashes of the masks and of y.

All other settings are the Part I inpainting settings: sigma = 0.01, lr 0.02, 1000
iterations, DDIM timesteps (666, 333, 0), holdout ratio 0.9, K = 100, DPS step size 0.5.

### Changes from the first plan

* `blob<s>` (smoothed random field) replaces the planned square blocks. Square blocks
  cannot hit an exact pixel count at rho = 1/9 with 64-px blocks (1.8 blocks). A
  thresholded smooth field gives exact counts at any scale.
* Block sizes 4/16/64 became smoothing scales 2/8/32 px. A smoothed field with sigma s
  makes blobs about 3s wide, so the range of hole sizes is about the same.

---

## 3. Hypotheses, expected outcomes and decision rules

These were fixed before any Part III run. `analysis.py` applies the rules and writes the
verdicts to `REPORT.md`.

| | Hypothesis | Expected outcome | Decision rule |
|---|---|---|---|
| H1 | At a fixed ratio, clustered or structured masks score lower than random | lattice about the same as random (within 0.5 dB); blob2 0.5-2 dB lower; blob8 and stripes 2-5 dB lower; blob32 and border 5-10 dB lower. PSNR falls monotonically with clustering scale | supported for a family if dPSNR < -0.5 dB and Holm-adjusted Wilcoxon p < 0.05 in >= 3 of 4 dataset/prior pairs at both ratios |
| H2 | Coverage (log D_mean) explains PSNR beyond the ratio | yes, with a large effect (several dB per unit of log D_mean); the ratio alone explains little once D_mean is in the model | LRT, mixed model with vs without log D_mean, p < 0.01, and log D_mean coefficient <= -0.5 dB |
| H3 | The mismatched-prior penalty grows with hole size | the mismatch penalty is small for random and lattice (as in Part I, < 1 dB) and grows to several dB for blob32 and border, where the prior has to invent content | mismatch x log D_mean coefficient < 0, p < 0.05. The report also prints a stricter per-image check (added 2026-12-22, before any mismatched-prior result was analysed); trust it if the two disagree |
| H4 | HoldoutTopK is less reliable under clustered masks | oracle minus early-stopped gap about 0.2-0.5 dB for random/lattice, larger for blob32 and border (validation pixels sit next to training pixels and say little about the holes) | Kruskal-Wallis across families p < 0.05 |
| H5 | Ours' advantage over DPS shrinks as holes grow | Ours beats DPS for random and lattice (as in Part I); the gap shrinks or reverses for blob32 and border, since 3 DDIM steps are a weak generator for large missing regions | Spearman(D_mean, Ours-DPS dPSNR) < 0 across families |

If H1 and H2 hold, the answer to the research question is "density is not enough: spatial
coverage matters, and it matters more when the prior is mismatched (H3)". If H1 fails for
everything except `border`, the conclusion is that weak priors are robust to moderate
clustering and fail only for one large hole.

Absolute PSNR on CelebA will again be lower than the paper (Part I showed about -4 dB for
every method). All claims are within-dataset comparisons against `random`, so this offset
cancels out.

---

## 4. Outputs

```
part3_results/
├── config_used_<time>.yaml      exact config of each launch
├── masks/<ratio>/<family>/<index>.npz, masks/features.csv
├── results/<method>/<dataset>/<prior>/<ratio>/<family>/
│   ├── 00000.json               metrics, coverage features, hashes, runtime, GPU, peak memory
│   ├── 00000_recon.npy          main reconstruction (float16, [0,1], CxHxW)
│   └── 00000_curves.npz         per-iteration train loss / validation loss / PSNR (Ours)
├── failures/                    traceback of every failed task
├── logs/                        one log per worker
└── analysis/                    CSV tables, figures, validation.txt, REPORT.md
```

"Main" metrics (`main_psnr` etc.) are the early-stopped output for Ours and the final
sample for DPS, as in Part I. Ours also records `final_*` (last iterate) and `oracle_*`
(best PSNR over the iterations, which uses the ground truth and is reported only for H4).

---

## 5. Code map

| File | What it does |
|---|---|
| `run.py` | command-line entry point (`smoke-test`, `make-masks`, `pilot`, `run`, `status`, `analyze`) |
| `config.yaml` | the whole experiment grid and all hyper-parameters |
| `part3/config.py` | loads the config, enumerates conditions and tasks |
| `part3/masks.py` | exact-count mask families and coverage features |
| `part3/measurement.py` | image loading, deterministic seeds, measurement y = M(x + sigma n), holdout split |
| `part3/diffusion.py` | noise schedule, differentiable DDIM, DDPM step, model loading |
| `part3/optim.py` | AdamOnSphere (unchanged copy of the release) |
| `part3/methods.py` | `reconstruct_ours` (with HoldoutTopK) and `reconstruct_dps` |
| `part3/metrics.py` | PSNR / SSIM / LPIPS via pyiqa, as in Part I |
| `part3/tasks.py` | output layout and the atomic claim protocol |
| `part3/worker.py` | one process per device; runs tasks until none are left |
| `part3/launcher.py` | starts one worker per GPU, prints progress |
| `part3/analysis.py` | validation, statistics for H1-H5, figures, report |
| `tests/` | mask unit tests and equivalence tests against the released code |
| `slurm_example.sh` | how to run it under SLURM |
| `prepare_data.py` | builds `data_paper/<dataset>/` (256x256 PNGs + manifest) from Hugging Face or a local folder |
| `smoke_data/` | 2 images per dataset (64x64) for the smoke test |

Tests:

```bash
python -m pytest tests -q                                   # mask tests
UPSTREAM_REPO=/path/to/weak-diffusion-priors-inverse-problem python -m pytest tests -q
                                                            # + exact equivalence with weak_recon.py / dps_recon.py
```

---

## 6. Code audit: bugs found and how they are handled

Checked against the released `weak_recon.py`, `dps_recon.py`, `dmplug_recon.py`,
`util/early_stop.py`, `util/optimizer.py`, `src/DDIM_grad_sample.py` and `setup.py`.

| # | Issue in the released code | Effect | Here |
|---|---|---|---|
| 1 | **Measurement noise added after masking**: y = Mx + n puts noise into the unobserved pixels. | Ours is unaffected (its loss masks y again). DPS takes the gradient of ‖y − M x̂0‖, which then contains a constant ‖(1−M) n‖ ≈ 3.8 at rho = 1/4 (4.2 at 1/9). Late in sampling the observed residual is about 2.2, so DPS steps shrink by about half. This hurts Part I's DPS inpainting a little, and it would hurt more at lower rho, which would bias H5. | **Fixed**: y = M(x + sigma n). |
| 2 | Variance early stopping (`EarlyStop`, used by DMPlug and the Table 5 variance arms) keeps the image *when patience runs out*, about 100 iterations after the lowest-variance iterate. | The selected image is not the one the rule picked. This affects Part I Table 4 (DMPlug) and Table 5. | Not used in Part III. Worth noting in the Part I report. |
| 3 | `weak_recon.py` re-normalises x_T onto the sphere after every step, also for plain Adam. | The Part I "Adam" ablation is really Adam constrained to the sphere. | Not used in Part III (AdamOnSphere only). Already noted in REPRODUCTION.md. |
| 4 | The holdout split is a random subset of the observed pixels. | With clustered masks, validation pixels sit next to training pixels. | Kept on purpose; this is what H4 measures. |
| 5 | `SimpleHoldOutStop(patience=1000)` never stops before 1000 iterations, and the release stores every image that ever entered the top-K. | No early stop saves compute (the rule only *selects*); memory grows. | Same selection (tested), but only the K current images are kept. |
| 6 | Random numbers come from the global CUDA RNG. | The same seed can give different draws on different GPU models or orders. | All draws come from CPU generators keyed by (seed, image, stream), identical on any hardware. |
| 7 | Hard-coded Berzelius paths, `--gpus 1` per SLURM array task, the DPS step count fixed at 1000 in code. | Not portable. | All paths and settings in `config.yaml`; any GPU count. |

The 3-step DDIM sampler, the DDPM step, AdamOnSphere and the HoldoutTopK selection were
ported line by line. `tests/test_equivalence.py` runs the released functions and ours on
the same inputs and random numbers (tiny random UNet, CPU). Ours matches `weak_recon.py`
to within 1e-6 and DPS matches `dps_recon.py` to within 1e-5 when fed the released
(unfixed) measurement.

---

## 7. Compute and storage

| | Tasks | Assumed time per image (A100) | GPU-hours |
|---|---:|---:|---:|
| Ours | 2,800 | 4 min | ~190 |
| DPS | 1,400 | 3 min | ~70 |
| Pilot | 140 | | ~8 |
| Reruns (+15%) | | | ~40 |
| **Total** | **~4,300** | | **~300** |

These per-image times are guesses, because the repo has no Part I timing logs.
`python run.py status --pilot` replaces them with measured numbers. Disk use is about 2 GB
for the results (float16 reconstructions), plus about 12 KB of curves per task.
