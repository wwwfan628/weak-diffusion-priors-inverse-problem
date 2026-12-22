# Part III run guide: step by step

This guide takes you from an empty GPU server to the finished Part III statistics and
figures. Each step says **what to run**, **what it does**, **how long it takes** and
**what you should see**. Run every command from inside the unzipped `part3_spatial/`
folder unless a step says otherwise.

The times below are estimates; the pilot (step 7) replaces them with measured numbers.

| Step | What | Where it runs | Rough time |
|---|---|---|---|
| 1 | Check the server | GPU server | 5 min |
| 2 | Create the Python environment | GPU server | 10-20 min |
| 3 | Get the test images | GPU server | 10 min to 1 h |
| 4 | Edit `config.yaml` | anywhere | 5 min |
| 5 | Smoke test | CPU is enough | 1-5 min |
| 6 | Make the masks | CPU | under 1 min |
| 7 | Pilot run + timing check | GPU | 4-10 GPU-hours |
| 8 | Full run | GPUs | about 300 GPU-hours in total |
| 9 | Monitor, resume, fix failures | any | while step 8 runs |
| 10 | Analyse | CPU | 1-3 min |
| 11 | Fill in the report | you | |

---

## Step 1. Check the server

```bash
nvidia-smi
```

**What it does.** Lists the GPUs, their memory and the driver's CUDA version.

**What you should see.** One line per GPU. Check two things:

* **Memory:** each GPU needs at least 12 GB free per worker (16 GB or more is safer).
  An RTX 3090, 4090 or 5090, an A100 or an H100 is fine.
* **CUDA version** (top right): RTX 50xx (Blackwell) cards need a driver that supports
  **CUDA 12.8 or newer**. Older cards work with CUDA 11.8 or 12.x.

Also check free disk space where you will store results (`df -h .`). You need about
**5 GB**: about 2 GB of results, about 1 GB of model checkpoints and some room for logs.

---

## Step 2. Create the Python environment

```bash
# with conda (recommended)
conda create -n part3 python=3.11 -y
conda activate part3

# 1) PyTorch. Pick the line that matches step 1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50xx, or any GPU with a CUDA 12.8+ driver
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 # older drivers

# 2) everything else
pip install -r requirements.txt
```

**What it does.** Installs PyTorch built for your CUDA version, then diffusers (loads the
DDPM priors), pyiqa (PSNR, SSIM, LPIPS, as in Part I), scipy, pandas, statsmodels,
matplotlib and pytest.

**Check it worked:**

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

You should see a version of 2.7 or newer, `True`, and your GPU's name. If you see
`False`, or a warning that the GPU's compute capability is not supported (`sm_120`),
the PyTorch build does not match the GPU. Reinstall with the `cu128` line.

**Internet access.** The first run downloads the two DDPM checkpoints from Hugging Face
(`google/ddpm-ema-celebahq-256` and `google/ddpm-ema-bedroom-256`, about 450 MB each). pyiqa
also downloads the LPIPS/VGG weights. If the GPU nodes are offline, run step 5 or a single
pilot task once on a login node that has internet. You can also set `paths.hf_cache` in
`config.yaml` to a folder you filled elsewhere. As a last resort, set
`metrics.lpips: false`; PSNR and SSIM need no download.

---

## Step 3. Get the test images

Part III needs **50 images per dataset** at 256 x 256, in this layout:

```
data_paper/
├── celeba/    00000.png, 00001.png, ...   (CelebA-HQ)
└── bedroom/   00000.png, 00001.png, ...   (LSUN Bedroom)
```

The GitHub repository only holds 3 sample images per dataset. The original paper does not
publish its test images or an image list either: it only says it "randomly select[s] 100
test images", with no seed or IDs. So there are two options:

**Option A (preferred): Part I's images.** Ask Yifan for the `data_paper` folder from
Berzelius (`/home/x_yiflu/dataset/Datasets/data_paper/`), which is about 50 MB zipped. Unzip
it next to `part3_spatial/`. Then Part III uses the same images as Part I.

**Option B: make a fresh random set** with the included script:

```bash
pip install datasets
python prepare_data.py hf --name celeba --hf-dataset korexyz/celeba-hq-256x256 --split train
# bedroom: either a Hugging Face LSUN bedroom dataset ...
python prepare_data.py hf --name bedroom --hf-dataset <lsun-bedroom-dataset> --split train --image-column image
# ... or any folder of bedroom photos you downloaded
python prepare_data.py folder --name bedroom --src /path/to/lsun_bedroom_images
```

**What it does.** Draws 100 images at random with seed 42, converts each to RGB, resizes
the shorter side to 256 px, centre-crops to 256 x 256 and saves `00000.png` and onward.
It also writes `manifest.csv`, which says where each image came from. Part III uses the
first 50.

**What you should see.** `wrote 100 images to data_paper/celeba` (and the same for bedroom).
Open a few PNGs to check they look right.

If you use option B, note in the report that the images differ from Part I's. This does
not affect Part III's conclusions, because every comparison is between mask layouts on the
same images.

---

## Step 4. Edit `config.yaml`

Open `config.yaml` and set the paths:

```yaml
paths:
  data_root: /full/path/to/data_paper      # the folder from step 3
  output_root: /full/path/to/part3_results # where results go (needs ~3 GB)
  hf_cache: null                           # or a folder with the downloaded checkpoints
```

Leave everything else as it is: those are the planned experiment settings. The file
documents each one:

* `ratios: [0.25, 0.111111]`: the share of observed pixels (1/4 and 1/9).
* `mask_families`: random, lattice, blob2, blob8, blob32, stripes, border.
* `methods`: Ours with both priors on both datasets; DPS with the in-domain prior only.
* `ours` and `dps`: the same hyper-parameters as Part I inpainting.

If several servers share one filesystem, they must all use the **same** `output_root`.

---

## Step 5. Smoke test (always run this first)

```bash
python run.py smoke-test
```

**What it does.** Runs the whole pipeline on the CPU with a tiny untrained model, 2 small
images per dataset and a few iterations: masks, measurements, both methods, two parallel
workers, the claim files, resuming, and the analysis. It checks that the plumbing works.
It says nothing about the science, because the tiny model reconstructs noise.

**Time.** 1-5 minutes.

**What you should see at the end:**

```
SMOKE TEST PASSED
ALL CHECKS PASSED
```

Optionally also run the unit tests. The second command needs a checkout of the project
repository, and proves that our copy of the method gives exactly the same output as the
original `weak_recon.py` and `dps_recon.py`:

```bash
python -m pytest tests -q
UPSTREAM_REPO=/path/to/weak-diffusion-priors-inverse-problem python -m pytest tests -q   # ~3 min
```

---

## Step 6. Make the masks

```bash
python run.py make-masks
```

**What it does.** Creates every observation mask: 2 ratios x 7 families x 50 image
indices = 700 masks. Each mask keeps **exactly** round(rho x 65,536) pixels: 16,384 at
1/4 and 7,282 at 1/9. The same mask is used for image *i* of every dataset, method and
prior, so all comparisons are paired. It also writes `masks/features.csv` with each mask's
coverage features:

* **D_mean**: the mean distance from a missing pixel to the nearest observed pixel. This is
  the main "how big are the holes" number.
* **D_p95** and **D_max**: the 95th percentile and the largest of those distances.
* **n_holes**: the number of separate unobserved regions.

**Time.** Seconds. Workers would also create masks on the fly, but making them first
lets you look at them.

**What you should see.** A table of mean features per family. At rho = 1/4, D_mean is about
1.2 px for random and lattice, 3 px for blob2, 11 px for blob8, 42 px for blob32, 13 px
for stripes and 37 px for border.

---

## Step 7. Pilot run and timing check

```bash
python run.py pilot            # uses all GPUs; --gpus 0 for just one
python run.py status --pilot
```

**What it does.** Runs a small version of the grid: 5 CelebA images x 2 ratios x 7 mask
families x 2 methods, with the in-domain prior only. That is 140 reconstructions. It writes
to `<output_root>_pilot`, so it never mixes with the real run. `status --pilot` then prints,
per method:

* the measured **seconds per image** and **peak GPU memory**,
* the **projected worker-hours for the full grid**, computed from those timings. With one
  worker per GPU these are GPU-hours; with two per GPU, divide by two.

**Time.** About 4-10 GPU-hours, so 1-3 hours of wall time on 4 GPUs.

**What to check before going on:**

1. `failed 0`. If anything failed, the traceback is in `<output_root>_pilot/failures/`.
2. Peak memory is well below your GPU's memory. If it is below half, you can use
   `--workers-per-gpu 2` in step 8.
3. The projected GPU-hours fit your budget. The plan assumed about 300.
4. Run `python run.py analyze --pilot` and look at
   `<output_root>_pilot/analysis/fig_qualitative_celeba_*.png`. Reconstructions should look
   like faces for random and lattice masks, while blob32 and border should be visibly worse.
   If every image is noise, stop and check the data and checkpoints.

---

## Step 8. Full run

**One machine, all GPUs:**

```bash
python run.py run
```

**What it does.** Starts one worker process per GPU (each pinned with
`CUDA_VISIBLE_DEVICES`) and prints a progress line every minute. The grid has
4,200 reconstructions:

* Ours: 2 datasets x 2 priors x 2 ratios x 7 masks x 50 images = 2,800
* DPS: 2 datasets x 2 ratios x 7 masks x 50 images = 1,400

Each image is a separate task, so the work spreads evenly over any number of GPUs. Each
worker loads a prior once and keeps it.

**Other set-ups:**

| Situation | Command |
|---|---|
| only some GPUs | `python run.py run --gpus 0,1,3` |
| 2 workers per GPU (big cards, see step 7) | `python run.py run --workers-per-gpu 2` |
| several servers with a **shared** filesystem | run `python run.py run` on each server; same `config.yaml`, same `output_root` |
| several servers **without** a shared filesystem | on server *i* of *n*: `python run.py run --shard i/n`, then copy all `results/` folders into one `output_root` before step 10 |
| SLURM cluster | `sbatch slurm_example.sh` (edit the `#SBATCH` lines and the environment activation first); submit it several times to use several nodes |
| keep it running after you log out | `nohup python run.py run > run.log 2>&1 &` or use `tmux` / `screen` |

**Time.** About 300 GPU-hours in total (refined by step 7): for example about 3 days on
4 GPUs, or 1.5 days on 8.

**What you should see.** Lines like `[2.50 h] done 812/4200, failed 0`. Per-worker logs
in `output_root/logs/` show every finished image with its PSNR and runtime.

---

## Step 9. Monitor, resume and fix failures

```bash
python run.py status
```

This shows, per method, the images done, running and failed, the mean time per image, the
peak memory and the remaining GPU-hours.

* **Stopping and resuming.** Ctrl-C, a crash, a reboot or a SLURM time limit are all
  harmless. Run the same `run` command again and it continues. A task counts as done
  only once its result JSON is written, which is the last thing a worker does.
* **A crashed worker's tasks.** A crashed worker leaves claim files in `output_root/claims/`.
  The next `run` on the same machine releases them at once. Claims from other machines are
  taken over after 2 hours (`--stale-hours`).
* **Failed tasks.** Each failure writes a traceback to `output_root/failures/`. Read
  one. Common causes are GPU out of memory (use fewer workers per GPU) and a missing image
  (check `data_root`). After fixing the cause: `python run.py run --retry-failed`.
* **Changing a setting mid-run.** Don't. Each result stores a fingerprint of its config,
  and the analysis flags results that mix configs. To change a setting, use a new
  `output_root`.

---

## Step 10. Analyse

```bash
python run.py analyze
```

**What it does.** Reads every result and writes `output_root/analysis/`:

| File | Contents | Used for |
|---|---|---|
| `validation.txt` | completeness and consistency checks; **read this first** | that the run is complete and paired |
| `all_results.csv` | one row per reconstruction | your own plots |
| `condition_summary.csv` | mean and std of PSNR/SSIM/LPIPS, D_mean, runtime, memory per condition | Table R1 |
| `h1_family_vs_random.csv` | paired difference of each family vs random, with bootstrap 95% CI, Wilcoxon p and Holm-adjusted p | H1, Table R2 |
| `h2_h3_mixed_model.txt` | mixed model PSNR ~ ratio + dataset + mismatch + log D_mean + mismatch x log D_mean, with the likelihood-ratio test, plus a per-image check of H3 (trust it if the two disagree) | H2, H3, Table R3 |
| `h4_es_gap.csv` | oracle minus early-stopped PSNR per family, Kruskal-Wallis p | H4, Table R4 |
| `h5_ours_vs_dps.csv` | Ours (in-domain) minus DPS per family | H5, Table R5 |
| `REPORT.md` | short summary with the verdict for each hypothesis | the report's results text |
| `fig_mask_gallery` | one mask per family and ratio | Figure 1 |
| `fig_clustering_ladder` | PSNR vs clustering scale (random, blob2, blob8, blob32) | Figure 2 (key figure) |
| `fig_psnr_vs_coverage` | PSNR vs D_mean for every image | Figure 3 |
| `fig_es_gap` | early-stopping gap per family | Figure 4 |
| `fig_qualitative_*` | ground truth, measurement and reconstructions for image 0 | Figure 5 |

**What `validation.txt` checks:**

* every condition has all 50 images;
* no duplicates and no non-finite metrics;
* every method and prior saw the **same measurement** for each image (compared by hash);
* every dataset and method used the **same mask** for each image;
* every mask hits the target ratio exactly;
* all results of a method come from the same config.

If it says `PROBLEMS FOUND`, fix the cause before using any number. Usually some
conditions are incomplete, so run step 8 again.

**Time.** 1-3 minutes on a CPU.

---

## Step 11. Fill in the report

Open `Part3_report_template.docx`. Every results table and figure has a placeholder
that names the file and column it comes from. Copy the numbers from the CSV files and
insert the figures from `analysis/`. For each hypothesis, compare the result with the
expected outcome and the decision rule written in the template. Those rules were fixed
before the runs, so report the verdict even if it goes against the prediction.

---

## Quick reference

```bash
python run.py smoke-test                 # check the pipeline (CPU)
python run.py make-masks                 # masks + features
python run.py pilot && python run.py status --pilot
python run.py run [--gpus 0,1] [--workers-per-gpu 2] [--shard i/n] [--retry-failed]
python run.py status
python run.py analyze
python run.py <command> --set key=value  # override any config value
```
