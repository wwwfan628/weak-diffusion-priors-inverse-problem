# Reproduction of Weak Diffusion Priors Can Still Achieve Strong Inverse-Problem Performance

**FDD3610 HT26 — Final Project, Group 6, KTH Royal Institute of Technology**

Yifan Lu, Yufei Duan, Bowen Meng

## Overview

This project reproduces Tables 3, 4, and 5 of the original paper using the authors' publicly released implementation.

- [Original repository](https://github.com/jjia131/weak-diffusion-priors-inverse-problem)
- [Reproduction repository](https://github.com/wwwfan628/weak-diffusion-priors-inverse-problem)

Our reproduction covers 4,100 reconstructions across 49 experimental configurations. The scope is limited to the experiments described below, rather than the entire paper.

## Experimental scope

| Table | Experiment | Tasks | Configurations | New reconstructions |
|---|---|---|---:|---:|
| 3 | Cross-domain reconstruction | Inpainting, 4× super-resolution | 24 | 2,400 |
| 4 | Comparison with DMPlug | Inpainting, nonlinear deblurring | 9 | 900 |
| 5 | Ablation study | Gaussian deblurring, inpainting | 16 | 800 |
| Total | | | 49 | 4,100 |

Table 4 reuses 300 in-domain inpainting reconstructions from Table 3. Tables 3 and 4 use 100 images per setting; Table 5 uses 50 images per setting.

## Environment

Experiments were conducted on the Berzelius GPU cluster using the `weak_prior` Conda environment. The reproduced environment uses Python 3.12.7, PyTorch 2.6.0, torchvision 0.21.0, NumPy 2.2.3, transformers 4.37.2 and pyiqa 0.1.13.

```bash
conda env create -f environment_reproduced.yml
conda activate weak_prior
```

The exported environment may contain cluster-specific paths or dependencies; adjust these for your system if necessary. Follow the upstream README for additional dependencies and model access.

## Dataset preparation

We use CelebA-HQ, LSUN Bedroom and LSUN Church Outdoor. The reproduction uses 100 independently selected test images per domain (sampling seed 42), stored as RGB PNG images at 256 × 256 resolution. The ablation experiments use the first 50 images of each relevant prepared dataset.

Dataset sources used in this reproduction:

- CelebA-HQ: https://huggingface.co/datasets/korexyz/celeba-hq-256x256
- LSUN: https://huggingface.co/datasets/RichardErkhov/LSUN

Prepare the following directory structure:

```text
data_paper/
├── celeba/
├── bedroom/
└── church/
```

Each directory should contain 100 PNG images. Preserve the image filenames and ordering across methods. The exact test-image identities used in the paper were not established, so our samples may differ from the original ones.

## Experimental settings

| Task | Forward operator | Learning rate (Ours) | Holdout ratio |
|---|---|---:|---:|
| Inpainting | Random mask, 30% observed | 0.02 | 0.90 |
| Super-resolution | 4× downsampling | 0.01 | 0.95 |
| Gaussian deblurring | Kernel size 61, intensity 3.0 | 0.02 | 0.80 |
| Nonlinear deblurring | BKSE pretrained blur model | 0.01 | 0.90 |

All tasks use additive Gaussian noise with sigma = 0.01. Ours uses three DDIM steps and 1,000 optimization iterations, with AdamOnSphere and HoldoutTopK (K = 100) by default. DPS uses 1,000 sampling steps and an in-domain prior. DMPlug uses three DDIM steps and 1,000 optimization iterations with the released default settings. The base seed is 42.

The released implementation loads the EMA variants of the Google DDPM checkpoints for the three domains.

### Nonlinear deblurring dependency

Follow the upstream instructions to install [BKSE](https://github.com/VinAIResearch/blur-kernel-space-exploring) under `bkse/` and obtain `GOPRO_wVAE.pth`. Configure `bkse/options/generate_blur/default.yml` so the pretrained checkpoint resolves correctly from the project root. The local BKSE setup required import-path adjustments. See also the upstream [DPS discussion](https://github.com/DPS2022/diffusion-posterior-sampling/issues/1).

## Running the reproduction

Before submitting jobs, update the `PROJECT`, `DATA_ROOT`, `PYTHON`, log paths, email address and resource directives in the SLURM scripts to match your environment. Create the log directory first.

```bash
mkdir -p logs
```

### Table 3 — Cross-domain reconstruction

```bash
sbatch run_inpainting.slurm
sbatch run_dps_inpainting.slurm
sbatch run_ours_super.slurm
sbatch run_dps_super.slurm
```

Ours evaluates all nine combinations of target dataset and diffusion prior for each task. DPS uses a matching prior for each dataset.

### Table 4 — Comparison with DMPlug

```bash
sbatch run_dmplug_inpainting.slurm
sbatch run_ours_nonlinear.slurm
sbatch run_dmplug_nonlinear.slurm
```

Both methods use in-domain priors. The Ours inpainting results are reused from Table 3.

### Table 5 — Ablation study

```bash
sbatch run_ablation.slurm
```

Four combinations are evaluated on Bedroom and Church for both Gaussian deblurring and inpainting: Adam + Variance, Adam + HoldoutTopK, AdamSphere + Variance, and AdamSphere + HoldoutTopK.

## Result aggregation and visualization

Once all jobs finish, run the following CPU-only scripts from the project root:

```bash
python summarize_reproduction.py
python compare_with_paper.py
python visualize_reproduction.py --ids 00000
```

Check the dataset path and image normalization options in the visualization script before running it.

The aggregation script validates the expected 4,100 metric files across 49 groups, checks finite metric values and image IDs, and computes group means and standard deviations. It uses `final_*` metrics for DPS and `es_final_*` metrics for Ours, DMPlug and ablations, rather than ground-truth-selected oracle best scores.

Expected metric file counts:

| Directory | Count |
|---|---:|
| reproduction_results/ours | 2100 |
| reproduction_results/dps | 600 |
| reproduction_results/dmplug | 600 |
| reproduction_results/ablation | 800 |

Generated outputs include `reproduction_summary/` (CSV tables and statistics) and `presentation_assets/` (comparison tables, quantitative plots and qualitative reconstruction figures).

## Reproduction results

All 4,100 metric files were generated and passed the aggregation script's checks.

### Table 3 — Cross-domain reconstruction

All six out-of-domain super-resolution configurations outperform the in-domain DPS baseline in PSNR. In inpainting, five of six out-of-domain configurations outperform DPS in PSNR. The in-domain Ours configuration achieves the highest PSNR for every task–dataset pair. LPIPS improvements are not universal.

### Table 4 — Comparison with DMPlug

Ours outperforms DMPlug in 16 of 18 metric comparisons, with an average PSNR gain of approximately 0.347 dB. The exception is CelebA-HQ nonlinear deblurring, where DMPlug achieves slightly better PSNR and SSIM.

### Table 5 — Ablation study

| Task | Dataset | Adam + Variance | Adam + Holdout | AdamSphere + Variance | AdamSphere + Holdout |
|---|---|---:|---:|---:|---:|
| Gaussian | Church | 21.830 | 22.124 | 21.851 | 22.127 |
| Gaussian | Bedroom | 24.108 | 24.747 | 24.101 | 24.740 |
| Inpainting | Church | 24.680 | 24.743 | 24.650 | 24.745 |
| Inpainting | Bedroom | 27.699 | 28.422 | 27.679 | 28.437 |

HoldoutTopK improves PSNR in all eight paired setting comparisons, with an average gain of approximately 0.436 dB, close to the original paper's 0.442 dB. Adam and AdamSphere produce similar mean PSNR values; statistical equivalence has not been established.

## Limitations

- Exact numerical reproduction is only partially achieved. The largest discrepancies occur on CelebA-HQ, where all evaluated methods show lower PSNR than reported in the paper.
- Differences in image selection, preprocessing, checkpoints and software versions are possible explanations, not established causes.
- The released `weak_recon.py` applies spherical normalization after every optimizer update, including standard Adam. Thus, the Adam ablation is not a completely unconstrained Adam baseline. We retained this behavior rather than changing the released algorithm.
- Matching image IDs and seeds does not establish identical measurements across methods. Measurement consistency should be checked separately.
- Reported gains are descriptive averages, not claims of statistical significance.

## Conclusion

The reproduction supports the main empirical findings investigated in Tables 3–5: weak diffusion priors can remain effective under domain mismatch, the proposed method generally improves over DMPlug, and HoldoutTopK consistently improves reconstruction performance. Exact numerical agreement is not achieved in every setting.

## Acknowledgments

We thank the original authors for releasing their implementation. This repository is a course reproduction project; the original method and implementation are credited to the authors. Refer to the upstream repository for its citation and licensing information.
