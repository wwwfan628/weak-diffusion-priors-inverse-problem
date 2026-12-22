"""Validation, statistics and figures for Part III.

Run with ``python run.py analyze``. Everything is written to ``<output_root>/analysis/``:

* ``all_results.csv``           one row per reconstruction
* ``validation.txt``            completeness and consistency checks (read this first)
* ``condition_summary.csv``     mean / std per condition
* ``h1_family_vs_random.csv``   H1: each mask family vs random at the same ratio (paired)
* ``h2_h3_mixed_model.txt``     H2/H3: does coverage explain PSNR beyond the ratio? mismatch interaction
* ``h4_es_gap.csv``             H4: oracle - early-stopped PSNR per family
* ``h5_ours_vs_dps.csv``        H5: Ours (in-domain prior) vs DPS per family
* ``REPORT.md``                 short summary with the pre-registered verdicts
* ``fig_*.png / .pdf``          figures

Hypotheses and decision rules (fixed before running, see README):

H1  At a fixed ratio, clustered / structured masks give lower PSNR than random.
    Supported for a family if mean dPSNR < -0.5 dB and Holm-adjusted Wilcoxon p < 0.05
    in at least 3 of the 4 (dataset, prior) pairs at both ratios (Ours).
H2  A coverage feature (log D_mean) explains PSNR beyond the ratio.
    Supported if the likelihood-ratio test of the mixed model with log D_mean vs without
    it has p < 0.01 and the log D_mean coefficient is <= -0.5 dB (Ours, all conditions).
H3  The mismatched-prior penalty grows with D_mean: negative mismatch x log D_mean term, p < 0.05.
H4  HoldoutTopK selects worse iterates under clustered masks: the oracle-ES gap differs
    between families (Kruskal-Wallis p < 0.05) and is largest for blob32 / border.
H5  Ours' advantage over DPS shrinks as holes grow: Spearman correlation between a family's
    mean D_mean and its mean (Ours - DPS) dPSNR is negative across families.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .config import iter_conditions, list_images, ratio_tag
from .masks import load_mask, parse_family
from .tasks import Layout

METRICS = ["psnr", "ssim", "lpips"]


# ----------------------------------------------------------------------------- loading
def load_results(layout: Layout) -> pd.DataFrame:
    rows = []
    for p in sorted(layout.results.rglob("*.json")):
        if p.name.startswith("."):
            continue
        with open(p) as f:
            rows.append(json.load(f))
    if not rows:
        raise SystemExit(f"no results found under {layout.results}")
    df = pd.DataFrame(rows)
    df["ratio_tag"] = df["ratio"].map(ratio_tag)
    df["prior_type"] = np.where(df["method"] == "dps", "DPS (in-domain)",
                                np.where(df["mismatch"], "Ours (mismatched)", "Ours (in-domain)"))
    return df


def family_order(families: List[str]) -> List[str]:
    """random, lattice, blobs by scale, stripes, border."""
    def key(f):
        kind, p = parse_family(f)
        return {"random": (0, 0), "lattice": (1, 0), "blob": (2, p or 0),
                "stripes": (3, 0), "border": (4, 0)}[kind]
    return sorted(set(families), key=key)


# -------------------------------------------------------------------------- validation
def validate(df: pd.DataFrame, cfg: Dict) -> List[str]:
    """Return human-readable problems; an empty list means everything checks out."""
    problems = []
    expected = {c.key(): c for c in iter_conditions(cfg)}
    df_keys = df["method"] + "/" + df["dataset"] + "/" + df["prior"] + "/" + df["ratio_tag"] + "/" + df["family"]
    counts = df_keys.value_counts().to_dict()
    for k in expected:
        n = counts.get(k, 0)
        if n != cfg["n_images"]:
            problems.append(f"incomplete condition {k}: {n}/{cfg['n_images']} images")
    for k in counts:
        if k not in expected:
            problems.append(f"unexpected condition in results (not in config): {k}")
    if df.duplicated(["method", "dataset", "prior", "ratio_tag", "family", "index"]).any():
        problems.append("duplicate results for the same task")
    cols = [f"main_{m}" for m in ("psnr", "ssim")]
    bad = ~np.isfinite(df[cols].to_numpy(dtype=float)).all(axis=1)
    if bad.any():
        problems.append(f"{int(bad.sum())} results have non-finite PSNR/SSIM")
    # Same measurement for every method and prior of a (dataset, ratio, family, image).
    g = df.groupby(["dataset", "ratio_tag", "family", "index"])["y_hash"].nunique()
    if (g > 1).any():
        problems.append(f"{int((g > 1).sum())} images got different measurements across methods/priors")
    # Same mask for every dataset of a (ratio, family, image).
    g = df.groupby(["ratio_tag", "family", "index"])["mask_hash"].nunique()
    if (g > 1).any():
        problems.append(f"{int((g > 1).sum())} masks differ across datasets/methods")
    # Exact observation ratio.
    for (rt, fam), sub in df.groupby(["ratio_tag", "family"]):
        target = sub["ratio"].iloc[0]
        if (sub["rho_actual"] - target).abs().max() > 1.0 / (cfg["image_size"] ** 2):
            problems.append(f"mask ratio off target for {rt}/{fam}")
    for m, sub in df.groupby("method"):
        if sub["config_sha"].nunique() > 1:
            problems.append(f"method {m}: results come from {sub['config_sha'].nunique()} different configs")
    return problems


# ------------------------------------------------------------------------ statistics
def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(d: np.ndarray) -> float:
    from scipy import stats
    d = d[np.isfinite(d)]
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def paired_vs(df: pd.DataFrame, group_cols: List[str], compare_col: str, baseline: str,
              others: List[str]) -> pd.DataFrame:
    """Paired differences (other - baseline) on image index, with CI, Wilcoxon and Holm."""
    out = []
    for keys, sub in df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        base = sub[sub[compare_col] == baseline].set_index("index")
        rows = []
        for other in others:
            oth = sub[sub[compare_col] == other].set_index("index")
            common = base.index.intersection(oth.index)
            if len(common) == 0:
                continue
            row = dict(zip(group_cols, keys))
            row.update({compare_col: other, "n": len(common)})
            for m in METRICS:
                d = (oth.loc[common, f"main_{m}"] - base.loc[common, f"main_{m}"]).to_numpy(dtype=float)
                row[f"d_{m}_mean"] = float(np.nanmean(d)) if np.isfinite(d).any() else float("nan")
                if m == "psnr":
                    lo, hi = bootstrap_ci(d)
                    row.update({"d_psnr_ci_lo": lo, "d_psnr_ci_hi": hi, "p_wilcoxon": wilcoxon_p(d)})
            rows.append(row)
        if rows:
            for r, padj in zip(rows, holm([r["p_wilcoxon"] for r in rows])):
                r["p_holm"] = padj
            out.extend(rows)
    return pd.DataFrame(out)


def mixed_model(df: pd.DataFrame) -> str:
    """H2/H3: linear mixed model of PSNR (Ours) with a random intercept per image."""
    import statsmodels.formula.api as smf
    from scipy import stats

    d = df[df["method"] == "ours"].copy()
    if d["ratio_tag"].nunique() < 1 or len(d) < 20:
        return "not enough Ours results for the mixed model\n"
    d["logD"] = np.log(d["D_mean"].clip(lower=1e-3))
    d["mm"] = d["mismatch"].astype(int)
    d["img"] = d["dataset"] + "_" + d["index"].astype(str)
    fixed_base = "main_psnr ~ C(ratio_tag) + C(dataset) + mm"
    lines = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            red = smf.mixedlm(fixed_base, d, groups=d["img"]).fit(reml=False)
            full = smf.mixedlm(fixed_base + " + logD + mm:logD", d, groups=d["img"]).fit(reml=False)
        except Exception as e:  # singular designs on tiny pilot data
            return f"mixed model failed: {e}\n"
    lr = 2 * (full.llf - red.llf)
    p = float(stats.chi2.sf(lr, df=2))
    lines.append("H2/H3 mixed model (Ours), random intercept per image\n")
    lines.append(f"reduced: {fixed_base}")
    lines.append(f"full:    {fixed_base} + logD + mm:logD   (logD = log mean distance to nearest observed pixel)\n")
    lines.append(f"log-likelihood reduced {red.llf:.2f}, full {full.llf:.2f}; LR = {lr:.2f}, df = 2, p = {p:.3g}")
    b_d = float(full.params.get("logD", float("nan")))
    ok = p < 0.01 and b_d <= -0.5
    lines.append(f"logD coefficient (in-domain) = {b_d:.3f} dB per log-unit of D_mean")
    lines.append(f"H2 verdict (p < 0.01 and logD coefficient <= -0.5 dB): {'SUPPORTED' if ok else 'not supported'}\n")
    lines.append(full.summary().as_text())
    if "mm:logD" in full.params:
        b, pv = full.params["mm:logD"], full.pvalues["mm:logD"]
        lines.append(f"\nH3: mismatch x logD coefficient = {b:.3f} dB per log-unit, p = {pv:.3g}")
        lines.append(f"H3 verdict (negative, p < 0.05): {'SUPPORTED' if (b < 0 and pv < 0.05) else 'not supported'}")
    return "\n".join(lines) + "\n"


def h3_per_image(df: pd.DataFrame) -> str:
    """H3 robustness check: one slope per image, then a Wilcoxon test over the images.

    The mixed model has only a random intercept, so it treats an image's 14 masks as
    independent evidence about the mismatch slope and its p-value is too small. Here every
    image gives a single number: the slope of (mismatched - in-domain PSNR) on log D_mean.
    """
    d = df[df["method"] == "ours"].copy()
    d["logD"] = np.log(d["D_mean"].clip(lower=1e-3))
    keys = ["dataset", "index", "ratio_tag", "family"]
    ind = d[~d["mismatch"].astype(bool)].set_index(keys)
    mis = d[d["mismatch"].astype(bool)].groupby(keys)["main_psnr"].mean()
    j = ind[["logD", "main_psnr"]].join(mis.rename("mis"), how="inner").reset_index()
    j["penalty"] = j["mis"] - j["main_psnr"]
    slopes = []
    for _, g in j.groupby(["dataset", "index"]):
        r = g["ratio_tag"]  # remove each ratio's mean, as the mixed model does with C(ratio_tag)
        x = g["logD"] - g.groupby(r)["logD"].transform("mean")
        y = g["penalty"] - g.groupby(r)["penalty"].transform("mean")
        if len(g) >= 3 and (x ** 2).sum() > 0:
            slopes.append(float((x * y).sum() / (x ** 2).sum()))
    if len(slopes) < 5:
        return "H3 per-image check: needs in-domain and mismatched results for at least 5 images\n"
    s = np.array(slopes)
    p, (lo, hi) = wilcoxon_p(s), bootstrap_ci(s)
    ok = s.mean() < 0 and p < 0.05
    return (f"H3 per-image check: mean slope = {s.mean():.3f} dB per log-unit "
            f"(95% CI {lo:.3f} to {hi:.3f}, {len(s)} images), Wilcoxon p = {p:.3g} -> "
            f"{'agrees with H3' if ok else 'does NOT support H3'}\n"
            "H3 note: trust the per-image check if it disagrees with the mixed-model verdict\n")


def es_gap(df: pd.DataFrame) -> pd.DataFrame:
    """H4: oracle PSNR minus early-stopped PSNR, per family, plus a Kruskal-Wallis test."""
    from scipy import stats
    d = df[df["method"] == "ours"].copy()
    d["gap"] = d["oracle_psnr"] - d["es_psnr"]
    rows = []
    for (ds, pr, rt), sub in d.groupby(["dataset", "prior", "ratio_tag"]):
        groups = [g["gap"].to_numpy() for _, g in sub.groupby("family")]
        p = float(stats.kruskal(*groups).pvalue) if len(groups) > 1 and all(len(g) > 1 for g in groups) \
            and np.ptp(np.concatenate(groups)) > 0 else float("nan")
        # Every image appears under every family, so Friedman (paired) is the more sensitive test.
        wide = sub.pivot_table(index="index", columns="family", values="gap").dropna()
        p_paired = float(stats.friedmanchisquare(*wide.to_numpy().T).pvalue) \
            if wide.shape[0] > 1 and wide.shape[1] > 2 and np.ptp(wide.to_numpy()) > 0 else float("nan")
        for fam, g in sub.groupby("family"):
            rows.append({"dataset": ds, "prior": pr, "ratio_tag": rt, "family": fam, "n": len(g),
                         "gap_mean": g["gap"].mean(), "gap_median": g["gap"].median(),
                         "es_iter_median": g["es_iter"].median(),
                         "oracle_iter_median": g["oracle_iter"].median(), "p_kruskal": p,
                         "p_friedman": p_paired})
    return pd.DataFrame(rows)


def ours_vs_dps(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """H5: Ours with the in-domain prior vs DPS, paired per image, per family."""
    from scipy import stats
    d = df[(df["prior"] == df["dataset"])].copy()
    d = d[d["method"].isin(["ours", "dps"])]
    if d["method"].nunique() < 2:
        return pd.DataFrame(), "H5: needs both methods\n"
    d["cmp"] = d["method"]
    res = paired_vs(d, ["dataset", "ratio_tag", "family"], "cmp", "dps", ["ours"])
    if res.empty:
        return res, "H5: no paired results\n"
    dm = df.groupby(["ratio_tag", "family"])["D_mean"].mean().rename("D_mean").reset_index()
    res = res.merge(dm, on=["ratio_tag", "family"], how="left")
    text = []
    for (ds, rt), sub in res.groupby(["dataset", "ratio_tag"]):
        if len(sub) >= 3:
            rho, p = stats.spearmanr(sub["D_mean"], sub["d_psnr_mean"])
            text.append(f"{ds} {rt}: Spearman(D_mean, Ours-DPS dPSNR) = {rho:.2f} (p = {p:.3g}, "
                        f"{len(sub)} families) -> {'consistent with H5' if rho < 0 else 'not consistent with H5'}")
    return res, "\n".join(text) + "\n"


def h1_verdicts(h1: pd.DataFrame) -> pd.DataFrame:
    """Apply the H1 decision rule per family (Ours)."""
    d = h1[h1["method"] == "ours"]
    rows = []
    for fam, sub in d.groupby("family"):
        hit = (sub["d_psnr_mean"] < -0.5) & (sub["p_holm"] < 0.05)
        per_ratio = hit.groupby(sub["ratio_tag"]).sum()
        n_pairs = sub.groupby("ratio_tag").size()
        ok = bool(len(per_ratio) > 0 and all(per_ratio[r] >= min(3, n_pairs[r]) for r in per_ratio.index))
        rows.append({"family": fam, "pairs_significant_per_ratio": per_ratio.to_dict(),
                     "mean_d_psnr": float(sub["d_psnr_mean"].mean()),
                     "verdict": "lower than random (H1 supported)" if ok else "not clearly lower"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures
def _save(fig, path: Path):
    for ext in ("png", "pdf"):  # not with_suffix(): names contain dots such as r0.2500
        fig.savefig(path.parent / f"{path.name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")


def fig_clustering_ladder(df, out: Path):
    import matplotlib.pyplot as plt
    fams = [f for f in family_order(df["family"].unique()) if f == "random" or f.startswith("blob")]
    if len(fams) < 2:
        return
    xs = [0.0 if f == "random" else parse_family(f)[1] for f in fams]
    dsets, rts = sorted(df["dataset"].unique()), sorted(df["ratio_tag"].unique(), reverse=True)
    fig, axes = plt.subplots(len(dsets), len(rts), figsize=(4.6 * len(rts), 3.4 * len(dsets)),
                             squeeze=False, sharey="row")
    for i, ds in enumerate(dsets):
        for j, rt in enumerate(rts):
            ax = axes[i, j]
            sub = df[(df["dataset"] == ds) & (df["ratio_tag"] == rt)]
            for (method, prior), g in sub.groupby(["method", "prior"]):
                stats_ = g.groupby("family")["main_psnr"].agg(["mean", "sem"]).reindex(fams)
                label = f"{'DPS' if method == 'dps' else 'Ours'} / {prior} prior"
                ax.errorbar(range(len(fams)), stats_["mean"], yerr=1.96 * stats_["sem"], marker="o",
                            capsize=3, label=label, linestyle="--" if method == "dps" else "-")
            ax.set_xticks(range(len(fams)), ["random" if x == 0 else f"blob {x:g}px" for x in xs])
            ax.set_title(f"{ds}, rho = {float(rt[1:]):.3f}")
            ax.set_ylabel("PSNR (dB)")
            ax.grid(alpha=0.3)
        axes[i, -1].legend(fontsize=8, frameon=False)  # per row: the DPS prior differs by dataset
    fig.suptitle("PSNR vs clustering scale of the observed pixels (fixed ratio), mean +/- 95% CI")
    fig.tight_layout()
    _save(fig, out / "fig_clustering_ladder")
    plt.close(fig)


def fig_psnr_vs_coverage(df, out: Path):
    import matplotlib.pyplot as plt
    fams = family_order(df["family"].unique())
    cmap = plt.get_cmap("tab10")
    types = [t for t in ["Ours (in-domain)", "Ours (mismatched)", "DPS (in-domain)"] if t in set(df["prior_type"])]
    dsets = sorted(df["dataset"].unique())
    fig, axes = plt.subplots(len(dsets), len(types), figsize=(4.4 * len(types), 3.4 * len(dsets)),
                             squeeze=False, sharex=True, sharey="row")
    for i, ds in enumerate(dsets):
        for j, pt in enumerate(types):
            ax = axes[i, j]
            sub = df[(df["dataset"] == ds) & (df["prior_type"] == pt)]
            for k, fam in enumerate(fams):
                g = sub[sub["family"] == fam]
                ax.scatter(g["D_mean"], g["main_psnr"], s=8, alpha=0.6, color=cmap(k % 10), label=fam)
            ax.set_xscale("log")
            ax.set_title(f"{ds}: {pt}")
            ax.set_xlabel("mean distance to nearest observed pixel (px, log)")
            ax.set_ylabel("PSNR (dB)")
            ax.grid(alpha=0.3)
    axes[0, -1].legend(fontsize=7, markerscale=2, frameon=False)
    fig.tight_layout()
    _save(fig, out / "fig_psnr_vs_coverage")
    plt.close(fig)


def fig_es_gap(df, out: Path):
    import matplotlib.pyplot as plt
    d = df[df["method"] == "ours"].copy()
    if d.empty:
        return
    d["gap"] = d["oracle_psnr"] - d["es_psnr"]
    fams = family_order(d["family"].unique())
    rts = sorted(d["ratio_tag"].unique(), reverse=True)
    fig, axes = plt.subplots(1, len(rts), figsize=(5.5 * len(rts), 3.4), squeeze=False, sharey=True)
    for j, rt in enumerate(rts):
        sub = d[d["ratio_tag"] == rt]
        axes[0, j].boxplot([sub[sub["family"] == f]["gap"] for f in fams], showfliers=False)
        axes[0, j].set_xticks(range(1, len(fams) + 1), fams, rotation=30)
        axes[0, j].set_title(f"rho = {float(rt[1:]):.3f}")
        axes[0, j].set_ylabel("oracle - early-stopped PSNR (dB)")
        axes[0, j].grid(alpha=0.3)
    fig.suptitle("H4: how much HoldoutTopK loses against the best iterate (Ours)")
    fig.tight_layout()
    _save(fig, out / "fig_es_gap")
    plt.close(fig)


def fig_mask_gallery(cfg, layout: Layout, df, out: Path, index: int = 0):
    import matplotlib.pyplot as plt
    fams = family_order(df["family"].unique())
    rts = sorted(df["ratio_tag"].unique(), reverse=True)
    fig, axes = plt.subplots(len(rts), len(fams), figsize=(1.9 * len(fams), 2.1 * len(rts)), squeeze=False)
    for i, rt in enumerate(rts):
        for j, fam in enumerate(fams):
            p = layout.mask_path(rt, fam, index)
            ax = axes[i, j]
            ax.axis("off")
            if p.exists():
                ax.imshow(load_mask(p), cmap="gray", interpolation="nearest")
            if i == 0:
                ax.set_title(fam, fontsize=9)
        axes[i, 0].text(-0.15, 0.5, f"rho={float(rt[1:]):.3f}", transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="right")
    fig.suptitle("Observation masks (white = observed), image 0")
    fig.tight_layout()
    _save(fig, out / "fig_mask_gallery")
    plt.close(fig)


def fig_qualitative(cfg, layout: Layout, df, out: Path, index: int = 0):
    """GT, measurement and reconstructions for one image, one figure per dataset and ratio."""
    import matplotlib.pyplot as plt
    from PIL import Image

    fams = family_order(df["family"].unique())
    for ds in sorted(df["dataset"].unique()):
        try:
            gt = np.asarray(Image.open(list_images(cfg, ds)[index]).convert("RGB")) / 255.0
        except Exception:
            continue
        for rt in sorted(df["ratio_tag"].unique(), reverse=True):
            sub = df[(df["dataset"] == ds) & (df["ratio_tag"] == rt) & (df["index"] == index)]
            cols = sorted(sub[["method", "prior"]].drop_duplicates().itertuples(index=False),
                          key=lambda r: (r.method != "ours", r.prior != ds, r.prior))
            ncol = 2 + len(cols)
            fig, axes = plt.subplots(len(fams), ncol, figsize=(1.9 * ncol, 1.95 * len(fams)), squeeze=False)
            for i, fam in enumerate(fams):
                mp = layout.mask_path(rt, fam, index)
                mask = load_mask(mp) if mp.exists() else np.ones(gt.shape[:2], bool)
                meas = np.where(mask[..., None], gt, 0.5)
                panels = [("ground truth", gt), ("measurement", meas)]
                for r in cols:
                    row = sub[(sub["method"] == r.method) & (sub["prior"] == r.prior) & (sub["family"] == fam)]
                    arr = None
                    if len(row):
                        p = layout.results / r.method / ds / r.prior / rt / fam / f"{index:05d}_recon.npy"
                        if p.exists():
                            arr = np.load(p).astype(np.float32).transpose(1, 2, 0)
                    name = f"{'DPS' if r.method == 'dps' else 'Ours'} ({r.prior})"
                    if arr is not None:
                        name += f"\n{row['main_psnr'].iloc[0]:.1f} dB"
                    panels.append((name, arr))
                for j, (name, im) in enumerate(panels):
                    ax = axes[i, j]
                    ax.set_xticks([]); ax.set_yticks([])
                    if im is not None:
                        ax.imshow(np.clip(im, 0, 1))
                    ax.set_xlabel(name, fontsize=7)
                    if j == 0:
                        ax.set_ylabel(fam, fontsize=8)
            fig.suptitle(f"{ds}, rho = {float(rt[1:]):.3f}, image {index}")
            fig.tight_layout()
            _save(fig, out / f"fig_qualitative_{ds}_{rt}_{index:05d}")
            plt.close(fig)


# -------------------------------------------------------------------------------- main
def analyze(cfg: Dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")

    layout = Layout(cfg["paths"]["output_root"])
    out = layout.analysis
    out.mkdir(parents=True, exist_ok=True)
    df = load_results(layout)
    df.to_csv(out / "all_results.csv", index=False)

    problems = validate(df, cfg)
    (out / "validation.txt").write_text(
        "ALL CHECKS PASSED\n" if not problems else "PROBLEMS FOUND\n" + "\n".join(problems) + "\n")

    agg = {f"main_{m}": ["mean", "std"] for m in METRICS}
    agg.update({"D_mean": "mean", "runtime_s": "mean", "index": "count"})
    if "peak_mem_gb" in df:
        agg["peak_mem_gb"] = "max"
    summ = df.groupby(["method", "dataset", "prior", "ratio_tag", "family"]).agg(agg)
    summ.columns = ["_".join(c) if isinstance(c, tuple) else c for c in summ.columns]
    summ.to_csv(out / "condition_summary.csv")

    others = [f for f in family_order(df["family"].unique()) if f != "random"]
    h1 = paired_vs(df, ["method", "dataset", "prior", "ratio_tag"], "family", "random", others)
    h1.to_csv(out / "h1_family_vs_random.csv", index=False)
    h1v = h1_verdicts(h1) if not h1.empty else pd.DataFrame()

    mm_text = mixed_model(df) + "\n" + h3_per_image(df)
    (out / "h2_h3_mixed_model.txt").write_text(mm_text)

    gap = es_gap(df) if (df["method"] == "ours").any() else pd.DataFrame()
    gap.to_csv(out / "h4_es_gap.csv", index=False)

    h5, h5_text = ours_vs_dps(df)
    h5.to_csv(out / "h5_ours_vs_dps.csv", index=False)

    for fn in (fig_clustering_ladder, fig_psnr_vs_coverage, fig_es_gap):
        try:
            fn(df, out)
        except Exception as e:
            print(f"figure {fn.__name__} failed: {e}")
    for fn in (fig_mask_gallery, fig_qualitative):
        try:
            fn(cfg, layout, df, out)
        except Exception as e:
            print(f"figure {fn.__name__} failed: {e}")

    lines = ["# Part III results\n",
             f"{len(df)} reconstructions, {df.groupby(['method','dataset','prior','ratio_tag','family']).ngroups} conditions.\n",
             "## Validation\n", "All checks passed." if not problems else "\n".join(f"- {p}" for p in problems), "",
             "## H1: mask family vs random (Ours, PSNR)\n"]
    if not h1v.empty:
        lines += ["```", h1v.to_string(index=False), "```"]
    key_lines = [l for l in mm_text.splitlines() if l.startswith(("log-likelihood", "logD coefficient", "H2 verdict", "H3", "mixed model failed", "not enough"))]
    lines += ["", "## H2 / H3: mixed model\n", "```", *key_lines, "```", "",
              "See h2_h3_mixed_model.txt for the full model.", "", "## H4: early-stopping gap\n"]
    if not gap.empty:
        lines += ["```", gap.groupby("family")["gap_mean"].mean().round(3).to_string(), "```", "",
                  "p-values per setting (Kruskal-Wallis is the planned test, Friedman the paired version):", "",
                  "```", gap.groupby(["dataset", "prior", "ratio_tag"])[["p_kruskal", "p_friedman"]].first()
                  .to_string(float_format=lambda v: f"{v:.3g}"), "```"]
    lines += ["", "## H5: Ours (in-domain) vs DPS\n", h5_text]
    try:
        (out / "REPORT.md").write_text("\n".join(lines))
    except Exception:
        pass
    print(f"analysis written to {out}")
    print("validation:", "OK" if not problems else f"{len(problems)} problem(s), see validation.txt")
    return out
